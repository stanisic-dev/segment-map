from __future__ import annotations

import numpy as np
import pytest

from segmap.bootstrap import bootstrap_pvalue, cluster_bootstrap, moving_block_bootstrap, percentile_ci


def _clustered(rng: np.random.Generator, weeks: int = 50, per: int = 7, shock: float = 1.0):
    clusters = np.repeat(np.arange(weeks), per)
    values = rng.normal(0, shock, weeks)[clusters] + rng.normal(0, 1, weeks * per)
    return values, clusters


def test_cluster_bootstrap_covers_the_true_mean() -> None:
    """Weekly shocks make events dependent: the cluster interval keeps ~95 % coverage, an iid one does not."""
    rng = np.random.default_rng(42)
    runs, cover_cluster, cover_iid = 300, 0, 0
    for _ in range(runs):
        values, clusters = _clustered(rng)
        lo, hi = percentile_ci(cluster_bootstrap(values, clusters, 400, rng, median=False).mean, 0.95)
        cover_cluster += lo <= 0 <= hi
        lo, hi = percentile_ci(cluster_bootstrap(values, np.arange(values.size), 400, rng, median=False).mean, 0.95)
        cover_iid += lo <= 0 <= hi
    assert 0.88 <= cover_cluster / runs <= 0.99
    assert cover_iid / runs < 0.80


def test_cluster_bootstrap_shapes_and_hit_rate() -> None:
    rng = np.random.default_rng(0)
    values = np.array([1.0, -1.0, 2.0, 3.0, -2.0, 4.0])
    clusters = np.array(["b", "b", "a", "c", "c", "a"])  # unsorted labels on purpose
    reps = cluster_bootstrap(values, clusters, 300, rng)
    assert reps.mean.shape == reps.hit.shape == reps.median.shape == (300,)
    assert reps.hit.min() >= 0 and reps.hit.max() <= 1
    assert abs(reps.mean.mean() - values.mean()) < 0.3
    # a single cluster: every replicate is the sample itself
    one = cluster_bootstrap(values, np.zeros(6), 20, rng)
    assert (
        np.allclose(one.mean, values.mean())
        and np.allclose(one.hit, 4 / 6)
        and np.allclose(one.median, np.median(values))
    )
    assert cluster_bootstrap(values, clusters, 5, rng, median=False).median is None


def test_moving_block_bootstrap() -> None:
    rng = np.random.default_rng(1)
    # AR(1) with strong positive autocorrelation: longer blocks give a wider (more honest) spread
    x = np.zeros(600)
    for i in range(1, x.size):
        x[i] = 0.8 * x[i - 1] + rng.normal()
    short = moving_block_bootstrap(x, 1, 600, rng)
    long = moving_block_bootstrap(x, 30, 600, rng)
    assert long.mean.std() > 1.8 * short.mean.std()
    assert short.median.shape == (600,)
    # block longer than the series is clipped; median can be skipped
    tiny = moving_block_bootstrap(np.array([1.0, 2.0, 3.0]), 10, 50, rng, median=False)
    assert tiny.median is None and np.allclose(tiny.mean, 2.0)


@pytest.mark.parametrize(
    ("alt", "obs", "expect_small"),
    [("two-sided", 3.0, True), ("greater", 3.0, True), ("less", 3.0, False), ("less", -3.0, True)],
)
def test_bootstrap_pvalue(alt: str, obs: float, expect_small: bool) -> None:
    centred = np.random.default_rng(2).normal(0, 1, 2000)
    p = bootstrap_pvalue(obs, centred, alt)
    assert 0 < p <= 1
    assert (p < 0.01) == expect_small
