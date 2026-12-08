from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_events

from segmap import Config, cumulative, walk_forward

CFG = Config(outcome="y", segments=("g",), time="date", q=0.1, min_n=20, min_clusters=8)


def test_walk_forward_uses_no_future_data() -> None:
    df = make_events(n_days=1100, groups=6, effects={2: 0.5, 4: -0.5}, seed=8)
    wf = walk_forward(df, CFG, train_len="300D", test_len="120D")
    assert len(wf.steps) >= 5
    rng = np.random.default_rng(0)
    for k, step in wf.steps.iterrows():
        cut = step["test_from"]
        shuffled = df.copy()
        future = shuffled["date"] >= cut
        shuffled.loc[future, "y"] = rng.permutation(shuffled.loc[future, "y"].to_numpy()) * 3 - 1
        again = walk_forward(shuffled, CFG, train_len="300D", test_len="120D")
        # every step up to and including k was decided before `cut`: the same segments are selected
        assert again.steps.loc[:k, "selected"].tolist() == wf.steps.loc[:k, "selected"].tolist()
        assert again.steps.loc[:k, "train_n"].tolist() == wf.steps.loc[:k, "train_n"].tolist()


def test_walk_forward_finds_a_real_segment_out_of_sample() -> None:
    df = make_events(n_days=1400, groups=6, effects={2: 0.6}, seed=9)
    wf = walk_forward(df, CFG, train_len="365D", test_len="91D")
    assert all("g=2" in s for s in wf.steps["selected"].iloc[2:])  # picked up once there is enough data
    assert wf.summary["selection"]["mean"] > wf.summary["baseline"]["mean"] + 0.3
    assert 0 < wf.summary["selection"]["share"] < 0.4
    assert set(wf.events.columns) >= {"date", "score", "selected", "step"}
    cum = cumulative(wf, "date")
    assert cum["baseline"].iloc[-1] == pytest.approx(wf.events["score"].sum())
    assert cum["selection"].iloc[-1] == pytest.approx(wf.events.loc[wf.events["selected"], "score"].sum())


def test_rolling_window_and_negative_direction() -> None:
    df = make_events(n_days=1100, groups=4, effects={1: -0.6}, seed=10)
    wf = walk_forward(df, CFG, train="rolling", train_len="200D", test_len="100D", direction=-1)
    assert (wf.steps["train_n"] <= 201).all()
    assert any("g=1" in s for s in wf.steps["selected"])
    # score = direction × outcome, so a segment that falls is "right" when selected in direction -1
    assert wf.summary["selection"]["mean"] > 0
    assert wf.summary["baseline"]["n"] == len(wf.events)


def test_nothing_selected_and_user_clusters() -> None:
    df = make_events(n_days=500, groups=4, seed=12)
    df["cl"] = df["date"].dt.to_period("M").astype(str)
    wf = walk_forward(
        df, Config(outcome="y", segments=("g",), time="date", cluster="cl"), train_len="200D", test_len="100D"
    )
    assert wf.summary["selection"]["n"] == 0 and wf.summary["selection"]["share"] == 0
    assert "cl" in wf.events.columns
    assert (cumulative(wf, "date")["selection"] == 0).all()


def test_no_steps_and_errors() -> None:
    df = make_events(n_days=100, groups=2, seed=13)
    wf = walk_forward(df, CFG, train_len="365D")
    assert wf.steps.empty and wf.events.empty and wf.summary["baseline"]["n"] == 0
    with pytest.raises(ValueError, match="time column"):
        walk_forward(df, Config(outcome="y", segments=("g",), cluster="g"))
    with pytest.raises(ValueError, match="train"):
        walk_forward(df, CFG, train="sliding")
    with pytest.raises(ValueError, match="direction"):
        walk_forward(df, CFG, direction=0)


def test_gap_in_data_skips_empty_windows() -> None:
    a = make_events(n_days=400, groups=2, seed=14, start="2020-01-06")
    b = make_events(n_days=200, groups=2, seed=15, start="2022-01-03")
    wf = walk_forward(pd.concat([a, b]), CFG, train_len="300D", test_len="60D")
    assert (wf.steps["test_n"] > 0).all()
