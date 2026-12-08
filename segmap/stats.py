"""Per-segment statistics, Benjamini–Hochberg and the segment map.

A *segment* is one combination of values of the segment columns (``weekday=Mon, regime=above``). With
``levels="all"`` every non-empty subset of the columns is also a segment family (``weekday=Mon`` on its own,
``regime=above`` on its own, and the cross), so the map shows where an effect lives and how wide it is.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats as sps

from .bootstrap import (
    bootstrap_pvalue,
    cluster_bootstrap,
    moving_block_bootstrap,
    percentile_ci,
)

PASSED = "Passed"
NOT_SIGNIFICANT = "Not significant"
COLLECTING = "Collecting data"
STATUSES = (PASSED, NOT_SIGNIFICANT, COLLECTING)

_FREQ = {"day": "D", "week": "W-SUN", "month": "M"}


@dataclass(frozen=True)
class Config:
    """Everything that changes a verdict, in one place."""

    #: column with the outcome of each event (a return, a P&L in R, a score …)
    outcome: str
    #: columns that define the segments
    segments: tuple[str, ...]
    #: column with the event time (needed for day/week/month clusters, moving blocks and walk-forward)
    time: str | None = None
    #: "day", "week", "month", or the name of a column that holds cluster ids
    cluster: str = "week"
    #: "cluster" (resample whole clusters) or "block" (circular moving-block bootstrap on the time order)
    method: str = "cluster"
    #: block length in events for the moving-block bootstrap
    block: int = 5
    #: "cross" = only full combinations, "all" = every subset of the segment columns too
    levels: str = "cross"
    #: null value of the mean
    null: float = 0.0
    #: "two-sided", "greater" or "less"
    alternative: str = "two-sided"
    #: "t" = cluster-robust t-test, "bootstrap" = null-centred bootstrap
    pvalue: str = "t"
    #: false discovery rate for Benjamini–Hochberg
    q: float = 0.10
    #: confidence level of the intervals
    level: float = 0.95
    #: gates: a segment below either is "Collecting data" and stays out of the BH family
    min_n: int = 30
    min_clusters: int = 8
    n_boot: int = 2000
    seed: int = 0
    #: compute bootstrap intervals (walk-forward switches this off for speed)
    intervals: bool = True

    def __post_init__(self) -> None:
        if self.method not in ("cluster", "block"):
            raise ValueError(f"method must be 'cluster' or 'block', not {self.method!r}")
        if self.levels not in ("cross", "all"):
            raise ValueError(f"levels must be 'cross' or 'all', not {self.levels!r}")
        if self.alternative not in ("two-sided", "greater", "less"):
            raise ValueError(f"alternative must be two-sided, greater or less, not {self.alternative!r}")
        if self.pvalue not in ("t", "bootstrap"):
            raise ValueError(f"pvalue must be 't' or 'bootstrap', not {self.pvalue!r}")
        if not 0 < self.q < 1 or not 0 < self.level < 1:
            raise ValueError("q and level must be between 0 and 1")
        if not self.segments:
            raise ValueError("at least one segment column is needed")


def benjamini_hochberg(pvalues: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Step-up BH. Returns (rejected mask, adjusted p-values), both in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * m / np.arange(1, m + 1)
    adjusted_sorted = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted
    below = np.nonzero(p[order] <= q * np.arange(1, m + 1) / m)[0]
    rejected = np.zeros(m, dtype=bool)
    if below.size:
        rejected[order[: below[-1] + 1]] = True
    return rejected, adjusted


def cluster_ids(df: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Cluster label of every row: a calendar period of the time column, or a user column."""
    if cfg.cluster in _FREQ:
        if cfg.time is None:
            raise ValueError(f"cluster={cfg.cluster!r} needs a time column")
        t = pd.to_datetime(df[cfg.time])
        return t.dt.to_period(_FREQ[cfg.cluster]).astype(str).to_numpy()
    if cfg.cluster not in df.columns:
        raise ValueError(f"cluster column {cfg.cluster!r} not found")
    return df[cfg.cluster].astype(str).to_numpy()


def segment_families(cfg: Config) -> list[tuple[str, ...]]:
    cols = tuple(cfg.segments)
    if cfg.levels == "cross":
        return [cols]
    return [c for k in range(1, len(cols) + 1) for c in combinations(cols, k)]


def label(columns: tuple[str, ...], key: tuple[object, ...]) -> str:
    return " · ".join(f"{c}={v}" for c, v in zip(columns, key, strict=True))


def _cluster_t_pvalue(values: np.ndarray, clusters: np.ndarray, null: float, alternative: str) -> float:
    """Cluster-robust t-test of the event-weighted mean (CR1 sandwich standard error, k - 1 degrees of freedom).

    Residuals are summed inside each cluster before they are squared, so events that move together count as one
    piece of evidence. The estimate is the same mean the table shows, so test and interval agree on what is tested.
    """
    values = np.asarray(values, dtype=float)
    _, idx = np.unique(clusters, return_inverse=True)
    k = int(idx.max()) + 1 if idx.size else 0
    if k < 2:
        return 1.0
    n = values.size
    mean = values.mean()
    resid = np.bincount(idx.ravel(), weights=values - mean, minlength=k)
    var = k / (k - 1) * np.sum(resid**2) / n**2
    m = mean - null
    if var <= 1e-300:
        if m == 0:
            return 1.0
        if alternative == "greater":
            return 0.0 if m > 0 else 1.0
        if alternative == "less":
            return 0.0 if m < 0 else 1.0
        return 0.0
    t = m / np.sqrt(var)
    if alternative == "greater":
        return float(sps.t.sf(t, k - 1))
    if alternative == "less":
        return float(sps.t.cdf(t, k - 1))
    return float(2 * sps.t.sf(abs(t), k - 1))


def _one_segment(
    values: np.ndarray, clusters: np.ndarray, times: np.ndarray | None, cfg: Config, rng: np.random.Generator
) -> dict[str, float]:
    n = values.size
    k = np.unique(clusters).size
    mean = float(values.mean())
    row: dict[str, float] = {
        "n": n,
        "clusters": k,
        "mean": mean,
        "median": float(np.median(values)),
        "hit_rate": float((values > 0).mean()),
    }
    need_boot = cfg.intervals or cfg.pvalue == "bootstrap"
    reps = None
    if need_boot and n >= 2:
        if cfg.method == "cluster":
            reps = cluster_bootstrap(values, clusters, cfg.n_boot, rng, median=cfg.intervals)
        else:
            ordered = values if times is None else values[np.argsort(times, kind="stable")]
            reps = moving_block_bootstrap(ordered, cfg.block, cfg.n_boot, rng, median=cfg.intervals)
    if cfg.intervals:
        for name in ("mean", "hit", "median"):
            col = "hit_rate" if name == "hit" else name
            if reps is None:
                row[f"{col}_lo"] = row[f"{col}_hi"] = row[col]
            else:
                row[f"{col}_lo"], row[f"{col}_hi"] = percentile_ci(getattr(reps, name), cfg.level)
    if cfg.pvalue == "bootstrap":
        row["p"] = 1.0 if reps is None else bootstrap_pvalue(mean - cfg.null, reps.mean - mean, cfg.alternative)
    elif cfg.method == "block":
        # a time series without natural clusters: consecutive blocks of `block` events act as the clusters
        order = np.argsort(times, kind="stable") if times is not None else np.arange(n)
        blocks = np.arange(n) // max(1, cfg.block)
        row["p"] = _cluster_t_pvalue(values[order], blocks, cfg.null, cfg.alternative)
    else:
        row["p"] = _cluster_t_pvalue(values, clusters, cfg.null, cfg.alternative)
    return row


def segment_map(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row per segment with n, clusters, mean / median / hit rate (+ intervals), p, BH-adjusted p and status.

    Segments below ``min_n`` or ``min_clusters`` are "Collecting data" and are not part of the BH family, so a
    pile of tiny segments cannot dilute (or inflate) the verdict on the rest.
    """
    missing = [c for c in (cfg.outcome, *cfg.segments) if c not in df.columns]
    if missing:
        raise ValueError(f"columns not found: {missing}")
    data = df.dropna(subset=[cfg.outcome]).reset_index(drop=True)
    values_all = data[cfg.outcome].to_numpy(dtype=float)
    clusters_all = cluster_ids(data, cfg)
    times_all = pd.to_datetime(data[cfg.time]).to_numpy() if cfg.time else None
    rng = np.random.default_rng(cfg.seed)

    rows = []
    for cols in segment_families(cfg):
        for key, idx in data.groupby(list(cols), sort=True, observed=True).indices.items():
            key = key if isinstance(key, tuple) else (key,)
            values = values_all[idx]
            stats = _one_segment(values, clusters_all[idx], None if times_all is None else times_all[idx], cfg, rng)
            rows.append(
                {
                    "segment": label(cols, key),
                    "level": len(cols),
                    "columns": cols,
                    **dict(zip(cols, key, strict=True)),
                    **stats,
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    gated = (out["n"] < cfg.min_n) | (out["clusters"] < cfg.min_clusters)
    out["p_adj"] = np.nan
    out["status"] = COLLECTING
    family = ~gated
    if family.any():
        rejected, adjusted = benjamini_hochberg(out.loc[family, "p"].to_numpy(), cfg.q)
        out.loc[family, "p_adj"] = adjusted
        out.loc[family, "status"] = np.where(rejected, PASSED, NOT_SIGNIFICANT)
    out["direction"] = np.sign(out["mean"] - cfg.null).astype(int)
    lead = ["segment", "level", "columns", *cfg.segments]
    return out[lead + [c for c in out.columns if c not in lead]]


def pooled(df: pd.DataFrame, cfg: Config) -> dict[str, float]:
    """The same statistics for all events together: the baseline every segment is compared with."""
    data = df.dropna(subset=[cfg.outcome]).reset_index(drop=True)
    values = data[cfg.outcome].to_numpy(dtype=float)
    times = pd.to_datetime(data[cfg.time]).to_numpy() if cfg.time else None
    return _one_segment(values, cluster_ids(data, cfg), times, cfg, np.random.default_rng(cfg.seed))
