"""Resampling that respects dependence between events.

Two schemes:

- **cluster bootstrap**: events that share a cluster (a day, a week, a user-given id) are drawn together, so a
  bad week counts as one bad draw, not as seven independent ones;
- **moving-block bootstrap**: for a single time-ordered series, draw overlapping blocks of consecutive events
  (circular, so every event has the same chance of being picked).

Both return arrays of bootstrap replicates of the mean, the hit rate (share of outcomes above zero) and the
median. Means and hit rates are vectorised; medians need the resampled values and are computed in a loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Replicates:
    mean: np.ndarray
    hit: np.ndarray
    median: np.ndarray | None


def _group(values: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Per-cluster sums, counts and value arrays, in order of first appearance of each cluster label."""
    _, first, inverse = np.unique(clusters, return_index=True, return_inverse=True)
    order = np.argsort(first)  # stable cluster order: the order they appear in the data
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    idx = rank[inverse.ravel()]
    k = order.size
    sums = np.bincount(idx, weights=values, minlength=k)
    counts = np.bincount(idx, minlength=k).astype(float)
    sort = np.argsort(idx, kind="stable")
    splits = np.cumsum(np.bincount(idx, minlength=k))[:-1]
    groups = np.split(values[sort], splits)
    return sums, counts, groups


def cluster_bootstrap(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    median: bool = True,
) -> Replicates:
    """Resample whole clusters with replacement; the number of clusters per replicate stays fixed."""
    values = np.asarray(values, dtype=float)
    sums, counts, groups = _group(values, np.asarray(clusters))
    hits, _, _ = _group((values > 0).astype(float), np.asarray(clusters))
    k = sums.size
    draw = rng.integers(0, k, size=(n_boot, k))
    n = counts[draw].sum(axis=1)
    mean = sums[draw].sum(axis=1) / n
    hit = hits[draw].sum(axis=1) / n
    med = None
    if median:
        med = np.array([np.median(np.concatenate([groups[j] for j in row])) for row in draw])
    return Replicates(mean, hit, med)


def moving_block_bootstrap(
    values: np.ndarray,
    block: int,
    n_boot: int,
    rng: np.random.Generator,
    median: bool = True,
) -> Replicates:
    """Circular moving-block bootstrap of a time-ordered series (values must already be sorted by time)."""
    values = np.asarray(values, dtype=float)
    n = values.size
    block = max(1, min(int(block), n))
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n] % n
    sample = values[idx]
    mean = sample.mean(axis=1)
    hit = (sample > 0).mean(axis=1)
    med = np.median(sample, axis=1) if median else None
    return Replicates(mean, hit, med)


def percentile_ci(replicates: np.ndarray, level: float) -> tuple[float, float]:
    tail = (1 - level) / 2
    lo, hi = np.quantile(replicates, [tail, 1 - tail])
    return float(lo), float(hi)


def bootstrap_pvalue(observed: float, centred: np.ndarray, alternative: str = "two-sided") -> float:
    """p-value from replicates of the mean drawn under the null (data shifted so its mean is the null value)."""
    b = centred.size
    if alternative == "greater":
        count = np.sum(centred >= observed)
    elif alternative == "less":
        count = np.sum(centred <= observed)
    else:
        count = np.sum(np.abs(centred) >= abs(observed))
    return float((1 + count) / (1 + b))
