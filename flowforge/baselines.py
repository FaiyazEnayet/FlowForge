"""Cheap strong temporal baselines for honest comparison.

FL4: a 25-epoch VAE against a 300-epoch tuned DDPM does not establish an
architecture-only advantage. These baselines are cheap, strong, and make
no neural-network assumptions:

(a) MovingBlockResampler: nonparametric, unconditional. Samples blocks
    of consecutive training windows (with replacement) to form new
    sequences. Preserves short-range temporal structure by construction.
    The block length is the tuning knob.

(b) VARBaseline: parametric, unconditional. Fits a vector autoregression
    of order p on flattened training windows with ridge regularization,
    then generates by simulating forward from a random training window
    start. Captures linear temporal dynamics.

(c) RegimeMatchedChunkCopyBaseline: nonparametric, conditional,
    offline batch matching. For a run of target regimes, copies the
    training block whose regimes are closest row by row. Because a
    whole block is matched against several target regime rows at
    once, later target rows can change which block is retrieved for
    earlier rows. That is acceptable for an offline conditional
    control scored against a known target set, but it is not causal
    per-query retrieval and must not be used where conditioning must
    be prefix-invariant. The depth benchmark uses per-query causal
    retrieval instead (flowforge/bench/baselines.py).

(d) ConditionalARBaseline: parametric, conditional, lightweight. A
    per-timestep vector autoregression inside each window, with the
    regime entering as an input, fit on within-window transitions only.

Session/segment discipline (C03): windows carry session and segment
identities. A copied block never wraps across a session or segment
boundary, VAR lag sequences are fitted only inside one valid session or
segment, and every generation reports the training-window indices it
came from, so the train-only origin of every output is checkable.
Block retrieval with block_len above 1 requires explicit session or
segment identities; without them it raises instead of silently
treating the array as one continuous recording. Callers whose array
genuinely is one continuous segment must say so with
assume_single_segment=True.

All baselines report sampling latency and peak memory alongside quality
metrics, so quality is always weighed against compute cost. None of
them performs a neural function evaluation, so their NFE is 0.

Inputs are validated up front: block lengths, orders, and generation
counts must be positive integers, ridge penalties finite and
non-negative, and window and regime arrays non-empty, correctly shaped,
and finite, with target regimes matching the training regime width.
Impossible or non-finite inputs raise a ValueError naming the
parameter instead of hanging or silently degenerating, so a reported
train-only source always means the matching actually happened.
"""

from __future__ import annotations

import time
import tracemalloc

import numpy as np

from .data import N_FEATURES, WINDOW
from .models import set_seed


def _positive_int(name: str, value) -> int:
    """A count-like parameter: a genuine positive integer.

    Booleans and floats are rejected even when they look integral, so
    block_len=0 can never send generation into a loop that extends by
    nothing, and n=True can never silently mean one window.
    """
    if isinstance(value, bool) \
            or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(
            f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _finite_nonnegative(name: str, value):
    """A penalty-like parameter: finite and non-negative."""
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)) \
            or value < 0 \
            or (isinstance(value, (float, np.floating))
                and not np.isfinite(value)):
        raise ValueError(
            f"{name} must be a finite non-negative number, "
            f"got {value!r}")
    return value


def _check_finite(name: str, arr: np.ndarray) -> None:
    """Reject NaN/inf without forcing a float64 copy of a large array.

    Integer arrays are finite by construction. Float arrays are
    scanned in first-axis chunks in their own dtype.
    """
    if arr.dtype.kind != "f" or arr.size == 0:
        return
    per_row = max(1, arr.size // max(1, arr.shape[0]))
    rows = max(1, (1 << 20) // per_row)
    for start in range(0, arr.shape[0], rows):
        if not np.isfinite(arr[start:start + rows]).all():
            raise ValueError(f"{name} must contain only finite values")


def _validate_windows(name: str, value) -> np.ndarray:
    """Window arrays: non-empty 3-D numeric and finite, dtype kept."""
    arr = np.asarray(value)
    if arr.ndim != 3 or 0 in arr.shape or arr.dtype.kind not in "fiu":
        raise ValueError(
            f"{name} must be a non-empty 3-D numeric array of "
            f"windows, got shape {arr.shape} and dtype {arr.dtype}")
    _check_finite(name, arr)
    return arr


def _validate_regimes(name: str, value, width: int | None = None
                      ) -> np.ndarray:
    """Regime arrays: non-empty 2-D numeric and finite, as float64.

    The width is generic (any width of at least 1), but a target array
    must agree with the training width it is matched against, so a
    narrower target can never broadcast silently across regime axes.
    """
    arr = np.asarray(value)
    if arr.ndim != 2 or 0 in arr.shape or arr.dtype.kind not in "fiu":
        raise ValueError(
            f"{name} must be a non-empty 2-D numeric array of "
            f"regimes, got shape {arr.shape} and dtype {arr.dtype}")
    if width is not None and arr.shape[1] != width:
        raise ValueError(
            f"{name} must have regime width {width} to match "
            f"regimes_train, got width {arr.shape[1]}")
    _check_finite(name, arr)
    return arr.astype(np.float64, copy=False)


def _segment_keys(n: int, session_ids=None, segment_ids=None) -> np.ndarray:
    """Integer key per window: equal keys <=> same session and segment.

    With neither identity supplied, every window shares one key (the
    whole array is one segment). Session and segment identities are
    combined, because segment labels may repeat across sessions.
    """
    if session_ids is None and segment_ids is None:
        return np.zeros(n, dtype=np.int64)
    ses = (np.zeros(n, dtype=np.int64) if session_ids is None
           else np.asarray(session_ids))
    seg = (np.zeros(n, dtype=np.int64) if segment_ids is None
           else np.asarray(segment_ids))
    if len(ses) != n or len(seg) != n:
        raise ValueError("session_ids/segment_ids must match the window "
                         "count")
    keys = np.empty(n, dtype=np.int64)
    seen: dict = {}
    for i in range(n):
        pair = (ses[i].item(), seg[i].item())
        if pair not in seen:
            seen[pair] = len(seen)
        keys[i] = seen[pair]
    return keys


def _require_continuity(block_len, session_ids, segment_ids,
                        assume_single_segment, continuity_ids=None):
    """Refuse silent single-segment assumption for block retrieval.

    Official paths must supply both session_ids and segment_ids
    (session identity alone cannot prove no internal recovery gap
    occurred), or one globally unique continuity_ids array encoding
    both. assume_single_segment remains for declared fixtures.
    """
    if block_len <= 1 or assume_single_segment:
        return
    if continuity_ids is not None:
        return
    if session_ids is None or segment_ids is None:
        raise ValueError(
            "block retrieval with block_len > 1 requires both "
            "session_ids and segment_ids (or globally unique "
            "continuity_ids) so copied blocks cannot silently span "
            "a recording or recovery boundary; pass "
            "assume_single_segment=True only when the array is one "
            "continuous segment")


def segment_ids_from_windows(session_ids, t_start, t_end,
                             stride: int = 10) -> np.ndarray:
    """Segment identity per window from session and window times.

    Windows inside one segment start exactly `stride` seconds apart and
    overlap in time. A new segment starts when the session changes, when
    the start does not continue the stride, or when the window starts
    after the previous window ended (a recording gap separates them).
    """
    if isinstance(stride, bool) or not isinstance(
            stride, (int, float, np.integer, np.floating)) \
            or stride <= 0 \
            or (isinstance(stride, (float, np.floating))
                and not np.isfinite(stride)):
        raise ValueError(
            f"stride must be a positive finite number, got {stride!r}")
    session_ids = np.asarray(session_ids)
    if session_ids.ndim != 1:
        raise ValueError(
            f"session_ids must be a 1-D array, got shape "
            f"{session_ids.shape}")
    times = []
    for name, value in (("t_start", t_start), ("t_end", t_end)):
        arr = np.asarray(value)
        if arr.ndim != 1 or arr.dtype.kind not in "fiu":
            raise ValueError(
                f"{name} must be a 1-D numeric array of window "
                f"times, got shape {arr.shape} and dtype {arr.dtype}")
        _check_finite(name, arr)
        times.append(arr.astype(np.float64, copy=False))
    t_start, t_end = times
    if not len(session_ids) == len(t_start) == len(t_end):
        raise ValueError(
            f"session_ids, t_start and t_end must have equal "
            f"lengths, got {len(session_ids)}, {len(t_start)} and "
            f"{len(t_end)}")
    n = len(t_start)
    seg = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        split = (session_ids[i] != session_ids[i - 1]
                 or t_start[i] != t_start[i - 1] + stride
                 or t_start[i] > t_end[i - 1])
        seg[i] = seg[i - 1] + (1 if split else 0)
    return seg


def _valid_block_starts(keys: np.ndarray, block_len: int) -> list[int]:
    """Start indices whose whole block stays inside one segment."""
    starts = []
    n = len(keys)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and keys[j + 1] == keys[i]:
            j += 1
        # segment run is [i, j]
        for s in range(i, j - block_len + 2):
            starts.append(s)
        i = j + 1
    return starts


def _timed(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return out, dt, peak / 1e6


def _psd_sqrt(cov: np.ndarray) -> np.ndarray:
    """Square root of a symmetric PSD matrix (Cholesky, eigh fallback)."""
    cov = 0.5 * (cov + cov.T)
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 0.0, None)
        return vecs * np.sqrt(vals)


class MovingBlockResampler:
    """Nonparametric unconditional baseline: resample blocks of
    training windows.

    To generate n windows: repeatedly pick a random valid block start
    and copy the `block_len` consecutive windows starting there. A block
    never wraps: starts are restricted to positions whose whole block
    lies inside one session/segment, so no output splices the end of
    one recording onto the start of another. The training indices
    behind every output window are reported in the stats, so the
    train-only origin of the generation is auditable.
    """

    kind = "unconditional"

    def __init__(self, x_train: np.ndarray, block_len: int = 4,
                 session_ids=None, segment_ids=None,
                 assume_single_segment: bool = False,
                 continuity_ids=None):
        self.block_len = _positive_int("block_len", block_len)
        _require_continuity(self.block_len, session_ids, segment_ids,
                            assume_single_segment, continuity_ids)
        self.x_train = _validate_windows("x_train", x_train)
        self.n = len(self.x_train)
        self.session_ids = session_ids
        self.segment_ids = segment_ids
        self.keys_ = (np.asarray(continuity_ids)
                      if continuity_ids is not None else
                      _segment_keys(self.n, session_ids, segment_ids))
        self.valid_starts_ = _valid_block_starts(self.keys_,
                                                 self.block_len)

    def generate(self, n: int, seed: int = 0) -> tuple[np.ndarray, dict]:
        n = _positive_int("n", n)
        if not self.valid_starts_:
            raise ValueError(
                f"no segment holds a full block of {self.block_len} "
                f"windows; block resampling cannot proceed without "
                f"wrapping across a session/segment boundary")
        rng = np.random.default_rng(seed)

        def _draw():
            idx: list[int] = []
            while len(idx) < n:
                s = int(self.valid_starts_[
                    rng.integers(0, len(self.valid_starts_))])
                idx.extend(range(s, s + self.block_len))
            return idx[:n]

        source, dt, peak_mb = _timed(_draw)
        gen = np.stack([self.x_train[i] for i in source]).astype(np.float32)
        stats = {
            "method": "moving_block",
            "kind": self.kind,
            "block_len": self.block_len,
            "sample_seconds": dt,
            "sample_seconds_per_1k": dt / max(n, 1) * 1000,
            "peak_memory_mb": peak_mb,
            "n_generated": n,
            "nfe": 0,
            "nfe_per_window": 0,
            "train_only_source": True,
            "source_indices": [int(i) for i in source],
        }
        if self.session_ids is not None:
            ses = np.asarray(self.session_ids)
            stats["source_session_ids"] = [int(ses[i]) for i in source]
        if self.segment_ids is not None:
            seg = np.asarray(self.segment_ids)
            stats["source_segment_ids"] = [int(seg[i]) for i in source]
        return gen, stats


class VARBaseline:
    """Regularized VAR(p) unconditional baseline on flattened windows.

    Each window is flattened to (WINDOW * N_FEATURES). A VAR(p) model is
    fit with ridge regularization: X[t] = A1 X[t-1] + ... + Ap X[t-p] + e.
    Lag sequences are taken only from runs of consecutive windows inside
    one session/segment: the window array is not one continuous series,
    and fitting across a boundary would train on joins that never
    happened. Generation starts from a valid in-segment window run and
    simulates forward, adding Gaussian noise with the residual
    covariance.
    """

    kind = "unconditional"

    def __init__(self, order: int = 2, ridge: float = 1.0):
        self.order = _positive_int("order", order)
        self.ridge = _finite_nonnegative("ridge", ridge)
        self.coef_ = None
        self.resid_cov_ = None
        self.dim_ = None
        self.window_ = None
        self.n_features_ = None
        self.fit_pair_indices_ = []
        self.n_lag_pairs_ = 0
        self._fit_keys = None

    def fit(self, x_train: np.ndarray, session_ids=None,
            segment_ids=None) -> "VARBaseline":
        x = _validate_windows("x_train", x_train).astype(
            np.float64, copy=False)
        n, L, F = x.shape
        d = L * F
        self.dim_ = d
        self.window_ = L
        self.n_features_ = F
        X = x.reshape(n, d)
        p = self.order
        keys = _segment_keys(n, session_ids, segment_ids)
        self._fit_keys = keys
        seqs = []
        for t in range(p, n):
            if np.all(keys[t - p:t + 1] == keys[t]):
                seqs.append(tuple(range(t - p, t + 1)))
        if len(seqs) < 2:
            raise ValueError(
                f"need at least 2 within-session lag sequences for "
                f"VAR({p}), found {len(seqs)}")
        self.fit_pair_indices_ = seqs
        self.n_lag_pairs_ = len(seqs)
        Y = np.stack([X[s[-1]] for s in seqs])
        Z = np.concatenate([np.stack([X[s[-1 - k]] for s in seqs])
                            for k in range(1, p + 1)], axis=1)
        # Ridge: (Z'Z + ridge*I)^{-1} Z'Y
        zt_z = Z.T @ Z + self.ridge * np.eye(Z.shape[1])
        self.coef_ = np.linalg.solve(zt_z, Z.T @ Y)
        resid = Y - Z @ self.coef_
        self.resid_cov_ = np.cov(resid, rowvar=False) + 1e-8 * np.eye(d)
        return self

    def generate(self, n: int, x_train: np.ndarray,
                 seed: int = 0, session_ids=None,
                 segment_ids=None) -> tuple[np.ndarray, dict]:
        n = _positive_int("n", n)
        assert self.coef_ is not None, "call fit() first"
        x = _validate_windows("x_train", x_train)
        if x.shape[1:] != (self.window_, self.n_features_):
            raise ValueError(
                f"x_train must have window/feature shape "
                f"{(self.window_, self.n_features_)} matching the "
                f"fitted windows, got {x.shape[1:]}")
        x = x.astype(np.float64, copy=False)
        set_seed(seed)
        rng = np.random.default_rng(seed)
        d = self.dim_
        p = self.order
        if session_ids is None and segment_ids is None \
                and self._fit_keys is not None and len(x) == len(self._fit_keys):
            keys = self._fit_keys
        else:
            keys = _segment_keys(len(x), session_ids, segment_ids)
        starts = [s for s in range(0, len(x) - p + 1)
                  if np.all(keys[s:s + p] == keys[s])]
        if not starts:
            raise ValueError(
                f"no valid in-segment run of {p} windows to start "
                f"VAR generation from")
        L = x.shape[1]
        F = x.shape[2]
        chol = _psd_sqrt(self.resid_cov_)
        used_starts: list[int] = []

        def _draw():
            out = []
            while len(out) < n:
                idx = int(starts[rng.integers(0, len(starts))])
                used_starts.append(idx)
                hist = [x[idx + k].reshape(d) for k in range(p)]
                for _ in range(p * 2):  # generate a few steps per start
                    if len(out) >= n:
                        break
                    # fit() stacks lag blocks most-recent-first
                    # (X[t-1], X[t-2], ...), so generation must
                    # present the history in that same order, not
                    # oldest-first as the list holds it
                    z = np.concatenate(
                        [hist[-1 - k] for k in range(p)])
                    nxt = z @ self.coef_ + chol @ rng.normal(size=d)
                    out.append(nxt.reshape(L, F))
                    hist.append(nxt)
            return out

        out, dt, peak_mb = _timed(_draw)
        gen = np.stack(out[:n]).astype(np.float32)
        stats = {
            "method": f"var_p{self.order}",
            "kind": self.kind,
            "order": self.order,
            "ridge": self.ridge,
            "sample_seconds": dt,
            "sample_seconds_per_1k": dt / max(n, 1) * 1000,
            "peak_memory_mb": peak_mb,
            "n_generated": n,
            "nfe": 0,
            "nfe_per_window": 0,
            "train_only_source": True,
            "source_start_indices": used_starts,
            "n_lag_pairs": self.n_lag_pairs_,
        }
        return gen, stats


class RegimeMatchedChunkCopyBaseline:
    """Nonparametric conditional baseline: copy the training block
    whose regimes best match the target regimes, row by row.

    Offline batch matching: each block is selected using several
    target regime rows simultaneously, so later target rows can
    change the block retrieved for earlier rows. This is not causal
    per-query retrieval; do not use it where prefix invariance of
    conditioning is required.

    Output row ``i`` is scored as conditioned on target regime
    ``i`` (cycling through the targets when more windows are asked
    for than targets supplied), so a copied block must match the
    whole run of target regimes it will stand in for, not only its
    first row. For each output block, every valid block start
    (inside one session/segment, never wrapping) is scored by the
    summed squared regime distance over the rows the block will
    emit, in train-standardized regime units, and the best block
    is copied verbatim. Matching only the block head would leave
    the remaining rows of each block conditioned on regimes nobody
    asked for, which understates the control a conditional
    generator has to beat. Every output window is a real training
    window, and the copied indices plus the mean row-aligned
    regime distance actually achieved are reported, so the
    baseline is exactly as strong as "just copy nearby real data"
    and nothing more.
    """

    kind = "conditional"

    def __init__(self, x_train: np.ndarray, regimes_train: np.ndarray,
                 block_len: int = 4, session_ids=None, segment_ids=None,
                 assume_single_segment: bool = False):
        self.block_len = _positive_int("block_len", block_len)
        _require_continuity(self.block_len, session_ids, segment_ids,
                            assume_single_segment)
        self.x_train = _validate_windows("x_train", x_train)
        self.regimes_train = _validate_regimes("regimes_train",
                                               regimes_train)
        if len(self.regimes_train) != len(self.x_train):
            raise ValueError("regimes_train must match the window count")
        self.session_ids = session_ids
        self.segment_ids = segment_ids
        self.keys_ = _segment_keys(len(self.x_train), session_ids,
                                   segment_ids)
        self.valid_starts_ = _valid_block_starts(self.keys_,
                                                 self.block_len)
        if not self.valid_starts_:
            raise ValueError(
                f"no segment holds a full block of {self.block_len} "
                f"windows for chunk copying")
        self.regime_mean_ = self.regimes_train.mean(axis=0)
        self.regime_std_ = self.regimes_train.std(axis=0)
        self.regime_std_[self.regime_std_ < 1e-12] = 1.0
        self._starts = np.asarray(self.valid_starts_)
        # Standardized regime of every training window, so a block
        # candidate can be scored on all of its rows, not its head.
        self._regimes_z = (
            (self.regimes_train - self.regime_mean_)
            / self.regime_std_)

    def generate(self, n: int, regimes_target: np.ndarray,
                 seed: int = 0) -> tuple[np.ndarray, dict]:
        n = _positive_int("n", n)
        target = _validate_regimes(
            "regimes_target", regimes_target,
            width=self.regimes_train.shape[1])
        tz = (target - self.regime_mean_) / self.regime_std_

        def _draw():
            idx: list[int] = []
            while len(idx) < n:
                # Rows this block will emit, and the target regime
                # each emitted row stands in for (targets cycle).
                emit = min(self.block_len, n - len(idx))
                d2 = np.zeros(len(self._starts))
                for k in range(emit):
                    t = tz[(len(idx) + k) % len(tz)]
                    d2 += np.sum(
                        (self._regimes_z[self._starts + k] - t) ** 2,
                        axis=1)
                s = int(self._starts[int(np.argmin(d2))])
                idx.extend(range(s, s + emit))
            return idx

        source, dt, peak_mb = _timed(_draw)
        # The match actually achieved, row by row, so a reader can
        # see how close the copied regimes sit to the regimes each
        # output row was conditioned on.
        target_rows = tz[np.arange(n) % len(tz)]
        regime_distance = np.sqrt(np.sum(
            (self._regimes_z[np.asarray(source)] - target_rows) ** 2,
            axis=1))
        gen = np.stack([self.x_train[i] for i in source]).astype(np.float32)
        stats = {
            "method": "regime_matched_chunk_copy",
            "kind": self.kind,
            "block_len": self.block_len,
            "sample_seconds": dt,
            "sample_seconds_per_1k": dt / max(n, 1) * 1000,
            "peak_memory_mb": peak_mb,
            "n_generated": n,
            "nfe": 0,
            "nfe_per_window": 0,
            "train_only_source": True,
            "source_indices": [int(i) for i in source],
            "mean_regime_distance": float(regime_distance.mean()),
            "max_regime_distance": float(regime_distance.max()),
        }
        if self.session_ids is not None:
            ses = np.asarray(self.session_ids)
            stats["source_session_ids"] = [int(ses[i]) for i in source]
        if self.segment_ids is not None:
            seg = np.asarray(self.segment_ids)
            stats["source_segment_ids"] = [int(seg[i]) for i in source]
        return gen, stats


class ConditionalARBaseline:
    """Lightweight conditional autoregressive comparator.

    A per-timestep VAR(`order`) inside each window: the next book-state
    vector is a ridge fit on the previous `order` vectors plus the
    window's regime. Fitting uses within-window transitions only, so no
    session or segment boundary can enter the fit by construction. The
    first step of a generated window comes from a regime-only ridge fit
    on training first steps; the rest is simulated forward with
    residual noise. Cheap, linear, and conditional: the comparator a
    neural conditional generator should clear without effort.
    """

    kind = "conditional"

    def __init__(self, order: int = 1, ridge: float = 1.0):
        self.order = _positive_int("order", order)
        self.ridge = _finite_nonnegative("ridge", ridge)
        self.coef_ = None
        self.first_coef_ = None
        self.resid_sqrt_ = None
        self.first_resid_sqrt_ = None
        self.n_transitions_ = 0
        self.regime_width_ = None

    def fit(self, x_train: np.ndarray,
            regimes_train: np.ndarray) -> "ConditionalARBaseline":
        x = _validate_windows("x_train", x_train).astype(
            np.float64, copy=False)
        regimes = _validate_regimes("regimes_train", regimes_train)
        n, L, F = x.shape
        if len(regimes) != n:
            raise ValueError("regimes_train must match the window count")
        p = self.order
        if L <= p:
            raise ValueError(f"window length {L} must exceed order {p}")
        R = regimes.shape[1]
        # transitions: for each window, t = p..L-1 (within window only)
        rows = n * (L - p)
        Z = np.empty((rows, p * F + R + 1))
        Y = np.empty((rows, F))
        r = 0
        for i in range(n):
            for t in range(p, L):
                Z[r, :p * F] = np.concatenate(
                    [x[i, t - k] for k in range(1, p + 1)])
                Z[r, p * F:p * F + R] = regimes[i]
                Z[r, -1] = 1.0
                Y[r] = x[i, t]
                r += 1
        self.n_transitions_ = rows
        pen = self.ridge * np.eye(Z.shape[1])
        pen[-1, -1] = 0.0  # do not penalize the intercept
        self.coef_ = np.linalg.solve(Z.T @ Z + pen, Z.T @ Y)
        resid = Y - Z @ self.coef_
        cov = np.cov(resid, rowvar=False) + 1e-8 * np.eye(F)
        self.resid_sqrt_ = _psd_sqrt(cov)
        # first-step model: x[:, 0] from the regime alone
        Z0 = np.column_stack([regimes, np.ones(n)])
        pen0 = self.ridge * np.eye(R + 1)
        pen0[-1, -1] = 0.0
        self.first_coef_ = np.linalg.solve(Z0.T @ Z0 + pen0, Z0.T @ x[:, 0])
        resid0 = x[:, 0] - Z0 @ self.first_coef_
        cov0 = np.cov(resid0, rowvar=False) + 1e-8 * np.eye(F)
        self.first_resid_sqrt_ = _psd_sqrt(cov0)
        self.n_features_ = F
        self.window_ = L
        self.regime_width_ = R
        return self

    def generate(self, n: int, regimes_target: np.ndarray,
                 seed: int = 0) -> tuple[np.ndarray, dict]:
        n = _positive_int("n", n)
        assert self.coef_ is not None, "call fit() first"
        target = _validate_regimes("regimes_target", regimes_target,
                                   width=self.regime_width_)
        rng = np.random.default_rng(seed)
        F, L, p = self.n_features_, self.window_, self.order

        def _draw():
            out = []
            for i in range(n):
                regime = target[i % len(target)]
                win = np.empty((L, F))
                hist: list[np.ndarray] = []
                for t in range(L):
                    if t < p:
                        mean = (np.concatenate([regime, [1.0]])
                                @ self.first_coef_)
                        step = mean + self.first_resid_sqrt_ @ rng.normal(size=F)
                    else:
                        z = np.concatenate(
                            [hist[-k] for k in range(1, p + 1)]
                            + [regime, [1.0]])
                        step = z @ self.coef_ + self.resid_sqrt_ @ rng.normal(size=F)
                    win[t] = step
                    hist.append(step)
                out.append(win)
            return out

        out, dt, peak_mb = _timed(_draw)
        gen = np.stack(out).astype(np.float32)
        stats = {
            "method": "conditional_ar",
            "kind": self.kind,
            "order": self.order,
            "ridge": self.ridge,
            "sample_seconds": dt,
            "sample_seconds_per_1k": dt / max(n, 1) * 1000,
            "peak_memory_mb": peak_mb,
            "n_generated": n,
            "nfe": 0,
            "nfe_per_window": 0,
            "train_only_source": True,
            "n_transitions_fit": self.n_transitions_,
        }
        return gen, stats
