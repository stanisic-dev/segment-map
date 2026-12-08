"""Walk-forward segment selection: choose on the past, score on the next window, judge the whole process.

For each step the segment map is built from training rows only (time strictly before the test window starts).
The segments that pass BH in the chosen direction are the selection; the next window's events that fall in any
selected segment are its out-of-sample result. The baseline is every event of the same windows. Nothing that
happens at or after a test window can change what was selected for it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .stats import PASSED, Config, pooled, segment_map


@dataclass
class WalkForward:
    #: one row per step: windows, number of training events, selected segments, test results
    steps: pd.DataFrame
    #: every out-of-sample event: time, score (direction × outcome), selected flag, step
    events: pd.DataFrame
    #: selection vs pooled baseline over all test windows
    summary: dict[str, dict[str, float]]


def _windows(times: pd.Series, train: str, train_len: str, test_len: str) -> list[tuple[pd.Timestamp, ...]]:
    t0, t1 = times.min(), times.max()
    tl, sl = pd.Timedelta(train_len), pd.Timedelta(test_len)
    out = []
    start = t0 + tl
    while start <= t1:
        lo = t0 if train == "expanding" else start - tl
        out.append((lo, start, start + sl))
        start = start + sl
    return out


def _members(df: pd.DataFrame, cfg: Config, selected: list[tuple[tuple[str, ...], tuple[object, ...]]]) -> np.ndarray:
    mask = np.zeros(len(df), dtype=bool)
    for cols, key in selected:
        m = np.ones(len(df), dtype=bool)
        for c, v in zip(cols, key, strict=True):
            m &= (df[c] == v).to_numpy()
        mask |= m
    return mask


def walk_forward(
    df: pd.DataFrame,
    cfg: Config,
    train: str = "expanding",
    train_len: str = "365D",
    test_len: str = "91D",
    direction: int = 1,
) -> WalkForward:
    """Replay segment selection through time.

    ``train="expanding"`` trains on everything before the test window, ``"rolling"`` on the last ``train_len``.
    ``direction=+1`` selects segments whose mean is significantly above the null, ``-1`` below it; the score of
    an event is ``direction × outcome`` so a higher score is always "the selection was right".
    """
    if cfg.time is None:
        raise ValueError("walk-forward needs a time column")
    if train not in ("expanding", "rolling"):
        raise ValueError("train must be 'expanding' or 'rolling'")
    if direction not in (1, -1):
        raise ValueError("direction must be 1 or -1")
    data = df.dropna(subset=[cfg.outcome]).copy()
    data["_t"] = pd.to_datetime(data[cfg.time])
    data = data.sort_values("_t", kind="stable").reset_index(drop=True)
    fit_cfg = replace(cfg, intervals=False)

    steps, events = [], []
    for i, (lo, start, end) in enumerate(_windows(data["_t"], train, train_len, test_len)):
        past = data[(data["_t"] >= lo) & (data["_t"] < start)]
        test = data[(data["_t"] >= start) & (data["_t"] < end)]
        if test.empty or past.empty:
            continue
        smap = segment_map(past.drop(columns="_t"), replace(fit_cfg, seed=cfg.seed + i))
        chosen = smap[(smap["status"] == PASSED) & (smap["direction"] == direction)]
        selected = []
        for _, r in chosen.iterrows():
            cols = r["columns"]
            selected.append((cols, tuple(r[c] for c in cols)))
        member = _members(test, cfg, selected)
        score = direction * test[cfg.outcome].to_numpy(dtype=float)
        events.append(
            pd.DataFrame(
                {
                    cfg.time: test[cfg.time].to_numpy(),
                    "score": score,
                    "selected": member,
                    "step": i,
                    **({cfg.cluster: test[cfg.cluster].to_numpy()} if cfg.cluster in test.columns else {}),
                }
            )
        )
        steps.append(
            {
                "step": i,
                "train_from": lo,
                "test_from": start,
                "test_to": test["_t"].max(),  # last event of the window (inclusive)
                "train_n": len(past),
                "selected": [s for s in chosen["segment"]],
                "test_n": len(test),
                "selected_n": int(member.sum()),
                "selected_mean": float(score[member].mean()) if member.any() else float("nan"),
                "baseline_mean": float(score.mean()),
            }
        )
    ev = (
        pd.concat(events, ignore_index=True)
        if events
        else pd.DataFrame(columns=[cfg.time, "score", "selected", "step"])
    )
    return WalkForward(pd.DataFrame(steps), ev, _summary(ev, cfg))


def _summary(ev: pd.DataFrame, cfg: Config) -> dict[str, dict[str, float]]:
    """Mean score with a bootstrap interval for the selection and for the baseline, plus the difference."""
    score_cfg = replace(cfg, outcome="score", segments=("selected",), null=0.0, alternative="two-sided", pvalue="t")
    out: dict[str, dict[str, float]] = {}
    for name, part in (("baseline", ev), ("selection", ev[ev["selected"].astype(bool)] if len(ev) else ev)):
        if len(part) == 0:
            out[name] = {"n": 0, "mean": float("nan"), "total": 0.0}
            continue
        st = pooled(part, score_cfg)
        st["total"] = float(part["score"].sum())
        out[name] = st
    out["selection"]["share"] = out["selection"]["n"] / max(1, out["baseline"]["n"])
    return out


def cumulative(wf: WalkForward, time: str) -> pd.DataFrame:
    """Cumulative score through the test windows: the selection (zero when nothing is selected) and the baseline."""
    ev = wf.events.sort_values(time, kind="stable")
    sel = np.where(ev["selected"].astype(bool), ev["score"], 0.0)
    return pd.DataFrame(
        {time: ev[time].to_numpy(), "baseline": ev["score"].cumsum().to_numpy(), "selection": np.cumsum(sel)}
    )


__all__ = ["WalkForward", "walk_forward", "cumulative"]
