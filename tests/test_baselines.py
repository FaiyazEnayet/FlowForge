"""Tests for cheap temporal baselines (FL4)."""

import numpy as np
import pytest

from flowforge.baselines import (
    ConditionalARBaseline,
    MovingBlockResampler,
    RegimeMatchedChunkCopyBaseline,
    VARBaseline,
    segment_ids_from_windows,
)


def _synth_windows(n=200, seed=0):
    rng = np.random.default_rng(seed)
    # AR(1)-like temporal structure across windows
    x = np.zeros((n, 60, 7))
    for i in range(1, n):
        x[i] = 0.7 * x[i - 1] + rng.normal(0, 0.5, size=(60, 7))
    return x.astype(np.float32)


def test_block_resampler_shapes_and_stats():
    x = _synth_windows()
    rs = MovingBlockResampler(x, block_len=4, assume_single_segment=True)
    gen, stats = rs.generate(50, seed=0)
    assert gen.shape == (50, 60, 7)
    assert np.isfinite(gen).all()
    assert stats["method"] == "moving_block"
    assert stats["n_generated"] == 50
    assert stats["sample_seconds"] >= 0
    assert stats["peak_memory_mb"] >= 0


def test_block_resampler_reproducible():
    x = _synth_windows()
    rs = MovingBlockResampler(x, block_len=4, assume_single_segment=True)
    g1, _ = rs.generate(20, seed=42)
    g2, _ = rs.generate(20, seed=42)
    assert np.array_equal(g1, g2)


def test_block_resampler_copies_training_windows():
    # Every generated window must exactly equal some training window.
    x = _synth_windows(n=50)
    rs = MovingBlockResampler(x, block_len=3, assume_single_segment=True)
    gen, _ = rs.generate(30, seed=1)
    train_set = {x[i].tobytes() for i in range(len(x))}
    for i in range(len(gen)):
        assert gen[i].tobytes() in train_set


def test_var_fit_and_generate():
    x = _synth_windows(n=200)
    var = VARBaseline(order=2, ridge=1.0).fit(x)
    assert var.coef_ is not None
    assert var.coef_.shape[1] == 60 * 7
    gen, stats = var.generate(30, x, seed=0)
    assert gen.shape == (30, 60, 7)
    assert np.isfinite(gen).all()
    assert stats["method"] == "var_p2"
    assert stats["sample_seconds_per_1k"] >= 0


def test_var_reproducible():
    x = _synth_windows(n=200)
    var = VARBaseline(order=2, ridge=1.0).fit(x)
    g1, _ = var.generate(10, x, seed=5)
    g2, _ = var.generate(10, x, seed=5)
    assert np.array_equal(g1, g2)


def test_var_generation_applies_lag_blocks_in_fit_order():
    # Known-truth AR(2): x_t = x_{t-1} - x_{t-2} plus small noise, in
    # two coordinates. fit() stacks the lag blocks most-recent-first,
    # so generation must apply them in that order; applying them
    # oldest-first (the history list order) simulates x_t =
    # x_{t-2} - x_{t-1} instead, a different process at the default
    # order of 2.
    rng = np.random.default_rng(0)
    n = 300
    seq = np.zeros((n, 2))
    seq[0] = (10.0, -6.0)
    seq[1] = (4.0, 9.0)
    for t in range(2, n):
        seq[t] = seq[t - 1] - seq[t - 2] + rng.normal(0, 0.01, 2)
    x = seq.reshape(n, 1, 2)
    var = VARBaseline(order=2, ridge=1e-6).fit(x)
    # the fit recovers the truth, lag block by lag block
    assert np.allclose(var.coef_[:2], np.eye(2), atol=0.05)
    assert np.allclose(var.coef_[2:], -np.eye(2), atol=0.05)
    gen, stats = var.generate(4, x, seed=0)
    s = stats["source_start_indices"][0]
    hist = [seq[s], seq[s + 1]]
    for i in range(4):
        expected = hist[-1] @ var.coef_[:2] + hist[-2] @ var.coef_[2:]
        # residual noise is the 0.01 fixture noise, so agreement is
        # at that scale, not at the scale of the swapped recurrence
        assert np.allclose(gen[i, 0], expected, atol=0.1), (
            f"step {i}: generated {gen[i, 0]}, recurrence {expected}")
        hist.append(expected)


@pytest.mark.parametrize("order", [2, 3])
def test_var_generation_lag_order_exact(order):
    # Exact companion check at orders 2 and 3: distinct known lag
    # blocks and zero residual covariance, so every generated window
    # is the fitted recurrence applied most-recent-first, exactly.
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 1, 2))
    var = VARBaseline(order=order, ridge=1.0).fit(x)
    blocks = [np.diag([0.5 + 0.1 * k, -0.3 - 0.1 * k])
              for k in range(order)]
    var.coef_ = np.concatenate(blocks, axis=0)
    var.resid_cov_ = np.zeros((2, 2))
    gen, stats = var.generate(2 * order, x, seed=0)
    s = stats["source_start_indices"][0]
    hist = [x[s + k, 0] for k in range(order)]
    for i in range(2 * order):
        expected = sum(hist[-1 - k] @ blocks[k] for k in range(order))
        assert np.allclose(gen[i, 0], expected, atol=1e-6)
        hist.append(expected)


# --- Input validation: impossible or non-finite inputs fail fast with a
# ValueError naming the parameter, instead of hanging or silently
# degenerating (for example a NaN regime making every distance NaN, so
# argmin copies the first block for every target). ---

def _tiny_windows(n=8, length=3, features=2, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, length, features))


def _tiny_regimes(n=8, width=2, seed=1):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, width))


def _fitted_baselines():
    """One ready-to-generate instance of each baseline on tiny data."""
    x = _tiny_windows()
    regimes = _tiny_regimes()
    return {
        "moving_block": (
            MovingBlockResampler(x, block_len=2, assume_single_segment=True),
            lambda b, n: b.generate(n, seed=0),
        ),
        "var": (
            VARBaseline(order=1, ridge=1.0).fit(x),
            lambda b, n: b.generate(n, x, seed=0),
        ),
        "chunk_copy": (
            RegimeMatchedChunkCopyBaseline(x, regimes, block_len=2, assume_single_segment=True),
            lambda b, n: b.generate(n, regimes[:2], seed=0),
        ),
        "conditional_ar": (
            ConditionalARBaseline(order=1, ridge=1.0).fit(x, regimes),
            lambda b, n: b.generate(n, regimes[:2], seed=0),
        ),
    }


@pytest.mark.parametrize("block_len", [0, -1, True, 2.5])
def test_moving_block_rejects_bad_block_len_at_construction(block_len):
    with pytest.raises(ValueError, match="^block_len must"):
        MovingBlockResampler(_tiny_windows(), block_len=block_len, assume_single_segment=True)


@pytest.mark.parametrize("block_len", [0, -1, True, 2.5])
def test_chunk_copy_rejects_bad_block_len_at_construction(block_len):
    with pytest.raises(ValueError, match="^block_len must"):
        RegimeMatchedChunkCopyBaseline(
            _tiny_windows(), _tiny_regimes(), block_len=block_len)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_chunk_copy_rejects_nonfinite_regimes_train(bad):
    regimes = _tiny_regimes()
    regimes[3, 1] = bad
    with pytest.raises(ValueError, match="^regimes_train must"):
        RegimeMatchedChunkCopyBaseline(_tiny_windows(), regimes, block_len=2, assume_single_segment=True)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_chunk_copy_rejects_nonfinite_regimes_target(bad):
    baseline = RegimeMatchedChunkCopyBaseline(
        _tiny_windows(), _tiny_regimes(), block_len=2,
        assume_single_segment=True)
    target = _tiny_regimes(n=2)
    target[0, 0] = bad
    with pytest.raises(ValueError, match="^regimes_target must"):
        baseline.generate(2, target, seed=0)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_conditional_ar_rejects_nonfinite_regimes(bad):
    regimes = _tiny_regimes()
    regimes[0, 0] = bad
    with pytest.raises(ValueError, match="^regimes_train must"):
        ConditionalARBaseline(order=1).fit(_tiny_windows(), regimes)
    baseline = ConditionalARBaseline(order=1).fit(
        _tiny_windows(), _tiny_regimes())
    target = _tiny_regimes(n=2)
    target[1, 1] = bad
    with pytest.raises(ValueError, match="^regimes_target must"):
        baseline.generate(2, target, seed=0)


@pytest.mark.parametrize("width", [1, 3])
def test_chunk_copy_rejects_regime_width_mismatch(width):
    baseline = RegimeMatchedChunkCopyBaseline(
        _tiny_windows(), _tiny_regimes(width=2), block_len=2,
        assume_single_segment=True)
    with pytest.raises(ValueError, match="^regimes_target must"):
        baseline.generate(2, _tiny_regimes(n=2, width=width), seed=0)


@pytest.mark.parametrize("width", [1, 3])
def test_conditional_ar_rejects_regime_width_mismatch(width):
    baseline = ConditionalARBaseline(order=1).fit(
        _tiny_windows(), _tiny_regimes(width=2))
    with pytest.raises(ValueError, match="^regimes_target must"):
        baseline.generate(2, _tiny_regimes(n=2, width=width), seed=0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_all_baselines_reject_nonfinite_windows(bad):
    x = _tiny_windows()
    x[2, 1, 0] = bad
    regimes = _tiny_regimes()
    with pytest.raises(ValueError, match="^x_train must"):
        MovingBlockResampler(x, block_len=2, assume_single_segment=True)
    with pytest.raises(ValueError, match="^x_train must"):
        RegimeMatchedChunkCopyBaseline(x, regimes, block_len=2, assume_single_segment=True)
    with pytest.raises(ValueError, match="^x_train must"):
        VARBaseline(order=1).fit(x)
    with pytest.raises(ValueError, match="^x_train must"):
        ConditionalARBaseline(order=1).fit(x, regimes)


def test_baselines_reject_misshapen_windows():
    regimes = _tiny_regimes()
    for x in (np.zeros((8, 3)), np.zeros((0, 3, 2)), np.zeros((8, 0, 2))):
        with pytest.raises(ValueError, match="^x_train must"):
            MovingBlockResampler(x, block_len=2, assume_single_segment=True)
        with pytest.raises(ValueError, match="^x_train must"):
            VARBaseline(order=1).fit(x)
        with pytest.raises(ValueError, match="^x_train must"):
            ConditionalARBaseline(order=1).fit(x, regimes)


@pytest.mark.parametrize("n", [0, -3, 2.5, True])
@pytest.mark.parametrize("name", ["moving_block", "var", "chunk_copy",
                                  "conditional_ar"])
def test_generate_rejects_bad_n(name, n):
    baseline, generate = _fitted_baselines()[name]
    with pytest.raises(ValueError, match="^n must"):
        generate(baseline, n)


@pytest.mark.parametrize("order", [0, -1, 1.5, True])
def test_var_and_conditional_ar_reject_bad_order(order):
    with pytest.raises(ValueError, match="^order must"):
        VARBaseline(order=order)
    with pytest.raises(ValueError, match="^order must"):
        ConditionalARBaseline(order=order)


@pytest.mark.parametrize("ridge", [-1.0, np.nan, np.inf, True])
def test_var_and_conditional_ar_reject_bad_ridge(ridge):
    with pytest.raises(ValueError, match="^ridge must"):
        VARBaseline(ridge=ridge)
    with pytest.raises(ValueError, match="^ridge must"):
        ConditionalARBaseline(ridge=ridge)


def test_var_generate_rejects_window_shape_change_since_fit():
    x = _tiny_windows()
    var = VARBaseline(order=1).fit(x)
    with pytest.raises(ValueError, match="^x_train must"):
        var.generate(2, _tiny_windows(length=4), seed=0)
    with pytest.raises(ValueError, match="^x_train must"):
        var.generate(2, _tiny_windows(features=3), seed=0)
    bad = _tiny_windows()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="^x_train must"):
        var.generate(2, bad, seed=0)


def test_segment_ids_rejects_length_mismatch():
    with pytest.raises(ValueError, match="session_ids"):
        segment_ids_from_windows([0, 0, 0, 0], [0.0, 10.0, 20.0],
                                 [60.0, 70.0, 80.0], stride=10)
    with pytest.raises(ValueError, match="t_end"):
        segment_ids_from_windows([0, 0, 0], [0.0, 10.0, 20.0],
                                 [60.0, 70.0], stride=10)


@pytest.mark.parametrize("stride", [0, -10, np.nan, np.inf, True])
def test_segment_ids_rejects_bad_stride(stride):
    with pytest.raises(ValueError, match="^stride must"):
        segment_ids_from_windows([0, 0], [0.0, 10.0], [60.0, 70.0],
                                 stride=stride)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_segment_ids_rejects_nonfinite_times(bad):
    with pytest.raises(ValueError, match="^t_start must"):
        segment_ids_from_windows([0, 0], [0.0, bad], [60.0, 70.0],
                                 stride=10)
    with pytest.raises(ValueError, match="^t_end must"):
        segment_ids_from_windows([0, 0], [0.0, 10.0], [60.0, bad],
                                 stride=10)


def test_chunk_copy_valid_path_source_indices_pinned():
    # Hand-computed with row-aligned scoring (the standardization
    # scale cancels in one dimension). Block 1 stands in for target
    # regimes (49, 0): start 2, regimes (20, 30), scores
    # 29^2 + 30^2 = 1741, beating start 4, regimes (40, 50), at
    # 9^2 + 50^2 = 2581, even though start 4 has the closer head.
    # Block 2 stands in for (1, 0): start 0 scores 1^2 + 10^2 = 101.
    x = np.arange(12, dtype=np.float64).reshape(6, 2, 1)
    regimes = np.array([[0.0], [10.0], [20.0], [30.0], [40.0], [50.0]])
    baseline = RegimeMatchedChunkCopyBaseline(x, regimes, block_len=2, assume_single_segment=True)
    gen, stats = baseline.generate(
        4, np.array([[49.0], [0.0], [1.0], [0.0]]), seed=0)
    assert stats["source_indices"] == [2, 3, 0, 1]
    assert np.array_equal(gen, x[[2, 3, 0, 1]].astype(np.float32))


def test_chunk_copy_matches_every_row_not_only_the_block_head():
    # Regression: matching used to score only the first window of a
    # block, so a block whose head regime matched exactly but whose
    # remaining rows sat far from their target regimes beat a block
    # that matched every row. Here the head-only winner is start 0
    # (regimes 0, 10, 10, 10 against targets 0, 0, 0, 0, a
    # row-aligned RMS regime distance of 8.66 in raw units), while
    # start 4 (0.1, 0.1, 0.1, 0.1) matches all four rows.
    x = np.arange(24, dtype=np.float64).reshape(12, 2, 1)
    regimes = np.array(
        [[0.0], [10.0], [10.0], [10.0],
         [0.1], [0.1], [0.1], [0.1],
         [5.0], [5.0], [5.0], [5.0]])
    baseline = RegimeMatchedChunkCopyBaseline(x, regimes, block_len=4, assume_single_segment=True)
    gen, stats = baseline.generate(4, np.zeros((4, 1)), seed=0)
    assert stats["source_indices"] == [4, 5, 6, 7]
    assert np.array_equal(gen, x[[4, 5, 6, 7]].astype(np.float32))
    # The achieved match is reported in standardized regime units:
    # every copied regime is 0.1 from its target, and the train
    # regime std is about 3.96, so the mean distance is about 0.025.
    assert stats["mean_regime_distance"] == pytest.approx(
        0.1 / regimes.std(), rel=1e-9)
    assert stats["max_regime_distance"] == pytest.approx(
        stats["mean_regime_distance"], rel=1e-9)


def test_chunk_copy_partial_final_block_and_target_cycling():
    # A final partial block is scored on the rows it emits, and
    # targets cycle when more windows are requested than supplied.
    x = np.arange(24, dtype=np.float64).reshape(12, 2, 1)
    regimes = np.array(
        [[0.0], [10.0], [10.0], [10.0],
         [0.1], [0.1], [0.1], [0.1],
         [5.0], [5.0], [5.0], [5.0]])
    baseline = RegimeMatchedChunkCopyBaseline(x, regimes, block_len=4, assume_single_segment=True)
    gen, stats = baseline.generate(5, np.zeros((4, 1)), seed=0)
    assert gen.shape == (5, 2, 1)
    # First block as above; the one emitted row of the second block
    # stands in for target row 0 again and the exact head match at
    # start 0 is now the right copy for that single row.
    assert stats["source_indices"] == [4, 5, 6, 7, 0]
    assert np.isfinite(stats["mean_regime_distance"])


def test_segment_ids_valid_path_pinned():
    seg = segment_ids_from_windows(
        [0, 0, 0, 1, 1], [0.0, 10.0, 100.0, 110.0, 120.0],
        [60.0, 70.0, 160.0, 170.0, 180.0], stride=10)
    assert seg.tolist() == [0, 0, 1, 2, 2]


def test_block_retrieval_requires_continuity_metadata():
    x = _synth_windows(n=20)
    regimes = np.zeros((20, 2))
    with pytest.raises(ValueError, match="requires both session_ids"):
        RegimeMatchedChunkCopyBaseline(x, regimes, block_len=4)
    with pytest.raises(ValueError, match="requires both session_ids"):
        MovingBlockResampler(x, block_len=4)
    # block_len=1 copies whole windows only, so no metadata needed.
    RegimeMatchedChunkCopyBaseline(x, regimes, block_len=1)
    MovingBlockResampler(x, block_len=1)


def test_attractive_block_across_boundary_is_excluded():
    # Two sessions of 6 windows. The regime-perfect 4-block starts
    # at index 4 and spans the boundary at index 6; with identities
    # supplied it must never be selected.
    x = _synth_windows(n=12)
    regimes = np.full((12, 1), 100.0)
    regimes[4:8] = 0.0  # perfect match, but crosses the boundary
    regimes[0:4] = 1.0
    regimes[8:12] = 2.0
    sessions = np.array([0] * 6 + [1] * 6)
    # Session identity alone is no longer enough: an internal
    # recovery gap would be invisible.
    with pytest.raises(ValueError, match="requires both"):
        RegimeMatchedChunkCopyBaseline(
            x, regimes, block_len=4, session_ids=sessions)
    baseline = RegimeMatchedChunkCopyBaseline(
        x, regimes, block_len=4, session_ids=sessions,
        segment_ids=np.zeros(12, dtype=np.int64))
    assert 4 not in baseline.valid_starts_
    assert 5 not in baseline.valid_starts_
    _, stats = baseline.generate(4, np.zeros((4, 1)), seed=0)
    source = stats["source_indices"]
    assert len({sessions[i] for i in source}) == 1
    # Best legal block is the last full block of session 0.
    assert source == [2, 3, 4, 5]
