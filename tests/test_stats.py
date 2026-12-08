from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_events

from segmap import COLLECTING, NOT_SIGNIFICANT, PASSED, Config, benjamini_hochberg, pooled, segment_map
from segmap.stats import _cluster_t_pvalue, cluster_ids, segment_families


def brute_bh(p: np.ndarray, q: float) -> np.ndarray:
    m = len(p)
    order = np.argsort(p)
    k = 0
    for i in range(1, m + 1):
        if p[order[i - 1]] <= q * i / m:
            k = i
    out = np.zeros(m, dtype=bool)
    out[order[:k]] = True
    return out


def test_bh_matches_the_definition() -> None:
    rng = np.random.default_rng(1)
    for _ in range(200):
        p = np.concatenate([rng.uniform(size=15), rng.uniform(0, 0.01, rng.integers(0, 5))])
        rej, adj = benjamini_hochberg(p, 0.1)
        assert np.array_equal(rej, brute_bh(p, 0.1))
        assert np.array_equal(rej, adj <= 0.1)
        assert np.all(adj >= p - 1e-12) and np.all(adj <= 1)


def test_bh_edge_cases() -> None:
    rej, adj = benjamini_hochberg(np.array([]), 0.1)
    assert rej.size == 0 and adj.size == 0
    rej, adj = benjamini_hochberg(np.array([0.01, 0.02, 0.03]), 0.05)
    assert rej.all() and np.allclose(adj, 0.03)
    # step-up: 0.04 alone fails 0.05 * 1/2 but passes as the 2nd of 2
    rej, _ = benjamini_hochberg(np.array([0.04, 0.045]), 0.1)
    assert rej.all()


def _null_runs(runs: int, groups: int, effects: dict[int, float], q: float) -> tuple[float, float, float]:
    """Average false discovery proportion, share of runs with any false discovery, and raw p<q rate."""
    fdp, any_false, raw_any = [], [], []
    cfg = Config(outcome="y", segments=("g",), time="date", intervals=False, min_n=20, min_clusters=8, q=q)
    for seed in range(runs):
        df = make_events(n_days=60 * groups, groups=groups, effects=effects, seed=seed)
        m = segment_map(df, cfg)
        null = ~m["g"].isin(list(effects))
        passed = m["status"] == PASSED
        false = int((passed & null).sum())
        fdp.append(false / max(1, int(passed.sum())))
        any_false.append(false > 0)
        raw_any.append(bool(((m["p"] < q) & null).any()))
    return float(np.mean(fdp)), float(np.mean(any_false)), float(np.mean(raw_any))


def test_null_segments_keep_fdr_at_q() -> None:
    q, runs = 0.10, 200
    fdr, fwer, raw = _null_runs(runs, 20, {}, q)
    # all segments null: FDR = chance of any discovery, must stay at or under q (+3 standard errors)
    assert fdr <= q + 3 * np.sqrt(q * (1 - q) / runs)
    # without the correction almost every run "finds" something
    assert raw > 0.7


def test_fdr_with_some_real_segments() -> None:
    q, runs = 0.10, 120
    fdr, _, _ = _null_runs(runs, 20, {0: 0.6, 1: -0.6, 2: 0.6, 3: 0.6}, q)
    assert fdr <= q + 3 * np.sqrt(q * (1 - q) / runs)


def test_planted_segment_passes_and_nulls_do_not() -> None:
    df = make_events(n_days=1400, groups=8, effects={3: 0.5}, seed=11)
    m = segment_map(df, Config(outcome="y", segments=("g",), time="date", n_boot=500))
    row = m[m["g"] == 3].iloc[0]
    assert row["status"] == PASSED and row["direction"] == 1
    assert row["mean_lo"] > 0 and row["hit_rate_lo"] > 0.5
    assert set(m.loc[m["g"] != 3, "status"]) <= {NOT_SIGNIFICANT, PASSED}
    assert (m.loc[m["g"] != 3, "status"] == NOT_SIGNIFICANT).sum() >= 6


def test_min_n_and_min_clusters_gate() -> None:
    df = make_events(n_days=400, groups=4, seed=2)
    df.loc[df.index[:10], "g"] = 99  # 10 events: under min_n
    # 50 events squeezed into 2 weeks: enough n, too few clusters
    extra = pd.DataFrame(
        {"date": pd.to_datetime(["2030-01-07"] * 25 + ["2030-01-14"] * 25), "g": 77, "side": "long", "y": 5.0}
    )
    m = segment_map(pd.concat([df, extra]), Config(outcome="y", segments=("g",), time="date", min_n=30, n_boot=200))
    small = m[m["g"] == 99].iloc[0]
    crowded = m[m["g"] == 77].iloc[0]
    assert small["status"] == COLLECTING and np.isnan(small["p_adj"])
    assert crowded["status"] == COLLECTING and crowded["clusters"] == 2
    assert (m.loc[~m["g"].isin([77, 99]), "status"] != COLLECTING).all()


def test_everything_gated_and_empty() -> None:
    df = make_events(n_days=40, groups=4, seed=3)
    m = segment_map(df, Config(outcome="y", segments=("g",), time="date", n_boot=100))
    assert (m["status"] == COLLECTING).all() and m["p_adj"].isna().all()
    empty = segment_map(df.iloc[:0], Config(outcome="y", segments=("g",), time="date"))
    assert empty.empty


def test_levels_all_adds_marginal_segments() -> None:
    df = make_events(n_days=600, groups=4, seed=4)
    cfg = Config(outcome="y", segments=("side", "g"), time="date", levels="all", n_boot=100)
    m = segment_map(df, cfg)
    assert segment_families(cfg) == [("side",), ("g",), ("side", "g")]
    assert list(m["level"].value_counts().sort_index()) == [6, 4]
    assert m.columns[:5].tolist() == ["segment", "level", "columns", "side", "g"]
    assert "side=long · g=0" in set(m["segment"])


def test_bootstrap_pvalue_and_block_method() -> None:
    df = make_events(n_days=900, groups=3, effects={1: 0.4}, week_sd=0.3, seed=5)
    for kw in ({"pvalue": "bootstrap"}, {"method": "block", "block": 7}, {"method": "block", "pvalue": "bootstrap"}):
        m = segment_map(df, Config(outcome="y", segments=("g",), time="date", n_boot=400, **kw))
        assert m.loc[m["g"] == 1, "status"].iloc[0] == PASSED
        assert m.loc[m["g"] == 1, "p"].iloc[0] < 0.01


def test_alternatives() -> None:
    df = make_events(n_days=900, groups=2, effects={0: 0.4, 1: -0.4}, seed=6)
    base = {"outcome": "y", "segments": ("g",), "time": "date", "n_boot": 300}
    up = segment_map(df, Config(alternative="greater", **base)).set_index("g")
    down = segment_map(df, Config(alternative="less", **base)).set_index("g")
    for m in (up, down):
        assert m["p"].between(0, 1).all()
    assert up.loc[0, "status"] == PASSED and up.loc[1, "status"] == NOT_SIGNIFICANT
    assert down.loc[1, "status"] == PASSED and down.loc[0, "status"] == NOT_SIGNIFICANT
    boot = segment_map(df, Config(alternative="greater", pvalue="bootstrap", **base)).set_index("g")
    assert boot.loc[0, "p"] < 0.01 and boot.loc[1, "p"] > 0.9
    boot = segment_map(df, Config(alternative="less", pvalue="bootstrap", **base)).set_index("g")
    assert boot.loc[1, "p"] < 0.01


def test_cluster_t_pvalue_degenerate_cases() -> None:
    c = np.array(["a", "b", "c"])
    assert _cluster_t_pvalue(np.array([1.0, 2.0, 3.0]), np.array(["a"] * 3), 0, "two-sided") == 1.0
    assert _cluster_t_pvalue(np.zeros(3), c, 0, "two-sided") == 1.0
    assert _cluster_t_pvalue(np.ones(3), c, 0, "two-sided") == 0.0
    assert _cluster_t_pvalue(np.ones(3), c, 0, "greater") == 0.0
    assert _cluster_t_pvalue(np.ones(3), c, 0, "less") == 1.0
    assert _cluster_t_pvalue(-np.ones(3), c, 0, "less") == 0.0
    assert _cluster_t_pvalue(-np.ones(3), c, 0, "greater") == 1.0


def test_single_event_segment_and_no_time_column() -> None:
    df = pd.DataFrame(
        {"g": ["a"] * 40 + ["b"], "cl": [i // 4 for i in range(41)], "y": np.r_[np.linspace(-1, 2, 40), 3]}
    )
    m = segment_map(df, Config(outcome="y", segments=("g",), cluster="cl", n_boot=100, min_n=5, min_clusters=2))
    b = m[m["g"] == "b"].iloc[0]
    assert b["n"] == 1 and b["mean_lo"] == b["mean_hi"] == 3 and b["status"] == COLLECTING
    blk = segment_map(df, Config(outcome="y", segments=("g",), cluster="cl", method="block", n_boot=50, min_n=5))
    assert blk["p"].between(0, 1).all()
    p = pooled(df, Config(outcome="y", segments=("g",), cluster="cl", n_boot=100))
    assert p["n"] == 41 and p["mean_lo"] < p["mean"] < p["mean_hi"]


def test_cluster_ids() -> None:
    df = pd.DataFrame(
        {"t": pd.to_datetime(["2024-01-01", "2024-01-07", "2024-01-08", "2024-02-01"]), "c": [1, 1, 2, 2]}
    )
    week = cluster_ids(df, Config(outcome="x", segments=("c",), time="t", cluster="week"))
    assert week[0] == week[1] != week[2]  # Monday to Sunday is one week
    assert len(set(cluster_ids(df, Config(outcome="x", segments=("c",), time="t", cluster="day")))) == 4
    assert len(set(cluster_ids(df, Config(outcome="x", segments=("c",), time="t", cluster="month")))) == 2
    assert list(cluster_ids(df, Config(outcome="x", segments=("c",), cluster="c"))) == ["1", "1", "2", "2"]
    with pytest.raises(ValueError, match="needs a time column"):
        cluster_ids(df, Config(outcome="x", segments=("c",), cluster="week"))
    with pytest.raises(ValueError, match="not found"):
        cluster_ids(df, Config(outcome="x", segments=("c",), cluster="nope"))


@pytest.mark.parametrize(
    "kw",
    [
        {"method": "jackknife"},
        {"levels": "some"},
        {"alternative": "bigger"},
        {"pvalue": "z"},
        {"q": 1.5},
        {"level": 0},
        {"segments": ()},
    ],
)
def test_config_validation(kw: dict) -> None:
    args = {"outcome": "y", "segments": ("g",), **kw}
    with pytest.raises(ValueError):
        Config(**args)


def test_missing_columns() -> None:
    with pytest.raises(ValueError, match="columns not found"):
        segment_map(pd.DataFrame({"y": [1.0]}), Config(outcome="y", segments=("g",)))
