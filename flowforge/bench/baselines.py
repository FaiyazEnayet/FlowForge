"""Depth benchmark baselines. Every baseline trains on train windows
only and declares its conditioning, so a depth model must beat the
strongest honest control, not the weakest.

Conditioning is causal: regime vectors summarize the 60 seconds
strictly before each target window, for retrieval queries, retrieval
candidates, and model inputs alike. The one exception is the oracle
diagnostic at the bottom, which is labeled as such and never enters
the bake-off gate (see docs/depth-causal-correction.md).
"""

from __future__ import annotations

import numpy as np

from .data import FEATURE_NAMES, regime_summary

IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}
# Features that describe flow during a second; a frozen book has none.
FLOW_FEATURES = ("log_mid_return_bps", "log_trade_count",
                 "signed_volume_ratio", "log_trade_volume",
                 "log_depth_updates")


def causal_persistence_windows(last_history_states, steps=60):
    """Causal persistence: hold the last observable historical state.

    Conditioning: the book state at the final history second
    (t-1 for a target starting at t), which is observable at
    generation time. Flow features take their no-change values
    (zero return, zero trades, zero updates) because a frozen book
    does not trade or update. Mutating any target observation
    cannot change this output. Note it receives the last book
    state, different information from the four-variable regime
    summary; docs/depth-benchmark.md registers it as an auxiliary
    sanity control in the gate, not an information-parity rival.
    """
    states = np.asarray(last_history_states, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"last_history_states shape {states.shape}, expected "
            f"(n, {len(FEATURE_NAMES)})")
    gen = np.repeat(states[:, None, :], steps, axis=1).copy()
    for name in FLOW_FEATURES:
        gen[:, :, IDX[name]] = 0.0
    return gen


def oracle_first_target_state_persistence_windows(real_windows):
    """DIAGNOSTIC ONLY: hold each target window's first book state.

    Reads the first second of the target window, information no
    generator has at generation time. Kept solely to preserve the
    retired persistence control for comparison. Never in the gate.
    """
    gen = np.repeat(np.asarray(real_windows)[:, :1, :],
                    real_windows.shape[1], axis=1).copy()
    for name in FLOW_FEATURES:
        gen[:, :, IDX[name]] = 0.0
    return gen


def chunk_copy_windows(train_windows, n, seed=0):
    """Unconditional copy of whole train windows, seeded."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(train_windows), size=n)
    return np.asarray(train_windows)[idx].copy(), idx


def _nearest(train_regimes, query_regimes, k=1, seed=0):
    """Exact nearest train indices by standardized regime distance.

    Scaling uses train regime std only (population std, frozen).
    Distance is squared Euclidean in standardized units. Ties break
    to the lowest train index. With k > 1, one of the k nearest is
    drawn uniformly per query with the given seed.
    """
    train_r = np.asarray(train_regimes, dtype=np.float64)
    query_r = np.asarray(query_regimes, dtype=np.float64)
    if train_r.ndim != 2 or query_r.ndim != 2 \
            or train_r.shape[1] != query_r.shape[1]:
        raise ValueError(
            f"regime shapes {train_r.shape} vs {query_r.shape}")
    scale = train_r.std(axis=0) + 1e-12
    train_z = train_r / scale
    query_z = query_r / scale
    k = max(1, min(int(k), len(train_z)))
    rng = np.random.default_rng(seed)
    chosen = np.empty(len(query_z), dtype=np.int64)
    for lo in range(0, len(query_z), 256):
        block = query_z[lo:lo + 256]
        dist = ((block[:, None, :] - train_z[None, :, :]) ** 2).sum(2)
        nearest = np.argsort(dist, axis=1, kind="stable")[:, :k]
        if k == 1:
            chosen[lo:lo + 256] = nearest[:, 0]
        else:
            pick = rng.integers(0, k, size=len(block))
            chosen[lo:lo + 256] = nearest[np.arange(len(block)), pick]
    return chosen


def causal_retrieval_windows(train_windows, train_regimes,
                             query_regimes, seed=0, k=1):
    """Causal regime retrieval: nearest train window by history.

    Conditioning: the causal regime vector of each query (60 seconds
    strictly before its target window), matched against causal
    regime vectors of train candidates from the same symbol (the
    caller passes one symbol at a time). Query and candidate keys
    use identical information, so this is the conditional control a
    generator faces under information parity. k=1 is deterministic
    nearest neighbor; k=8 draws uniformly among the eight nearest
    with the given seed for a stochastic variant.
    """
    train = np.asarray(train_windows)
    if len(train) != len(train_regimes):
        raise ValueError("train windows and regimes disagree in count")
    idx = _nearest(train_regimes, query_regimes, k=k, seed=seed)
    return train[idx].copy(), idx


def oracle_regime_chunk_copy_windows(train_windows, target_windows,
                                     seed=0, candidates=None):
    """DIAGNOSTIC ONLY: the retired oracle-conditioned baseline.

    Matches train windows to each target window's own regime
    summary, information no generator has at generation time. Kept
    solely to quantify how much oracle conditioning inflated the
    original baseline. Never use it in the bake-off gate or present
    it as an achievable causal baseline. With candidates=None the
    match is exact nearest neighbor; candidates=512 reproduces the
    original subsampled search.
    """
    train = np.asarray(train_windows)
    train_sum = regime_summary(train)
    target_sum = regime_summary(target_windows)
    if candidates is None:
        idx = _nearest(train_sum, target_sum, k=1, seed=seed)
        return train[idx].copy(), idx
    rng = np.random.default_rng(seed)
    scale = train_sum.std(axis=0) + 1e-12
    train_z = train_sum / scale
    chosen = []
    pool = np.arange(len(train))
    for target in target_sum / scale:
        cand = rng.choice(pool, size=min(candidates, len(pool)),
                          replace=False)
        dist = ((train_z[cand] - target) ** 2).sum(1)
        chosen.append(cand[int(np.argmin(dist))])
    idx = np.asarray(chosen)
    return train[idx].copy(), idx


# Retired name, kept as an alias so old imports fail loudly in docs
# rather than silently: this is the oracle diagnostic, not the gate.
regime_chunk_copy_windows = oracle_regime_chunk_copy_windows


class GaussianVARBaseline:
    """VAR(1) with Gaussian residuals on standardized features.

    Parametric control in the spirit of the existing VAR baseline:
    linear dynamics, no depth structure beyond feature covariance.
    Transitions are fit inside windows only, never across boundaries.
    """

    def __init__(self, ridge=1e-3):
        self.ridge = ridge

    def fit(self, train_windows):
        x = np.asarray(train_windows, dtype=np.float64)
        self.mean_ = x.reshape(-1, x.shape[-1]).mean(0)
        self.std_ = x.reshape(-1, x.shape[-1]).std(0) + 1e-12
        z = (x - self.mean_) / self.std_
        a = z[:, :-1].reshape(-1, z.shape[-1])
        b = z[:, 1:].reshape(-1, z.shape[-1])
        gram = a.T @ a + self.ridge * len(a) * np.eye(a.shape[1])
        self.coef_ = np.linalg.solve(gram, a.T @ b)
        resid = b - a @ self.coef_
        self.resid_cov_ = np.cov(resid.T) + 1e-9 * np.eye(a.shape[1])
        self.train_z_ = z
        return self

    def generate(self, n, steps, seed=0):
        rng = np.random.default_rng(seed)
        starts = self.train_z_[rng.integers(0, len(self.train_z_), n), 0]
        out = np.empty((n, steps, starts.shape[1]))
        out[:, 0] = starts
        chol = np.linalg.cholesky(self.resid_cov_)
        for t in range(1, steps):
            noise = rng.standard_normal((n, starts.shape[1])) @ chol.T
            out[:, t] = out[:, t - 1] @ self.coef_ + noise
        return out * self.std_ + self.mean_
