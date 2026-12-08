from __future__ import annotations

import numpy as np
import pandas as pd


def make_events(
    n_days: int = 700,
    groups: int = 10,
    effects: dict[int, float] | None = None,
    week_sd: float = 0.0,
    seed: int = 0,
    start: str = "2020-01-06",
) -> pd.DataFrame:
    """One event per day in a random group; outcome = group effect + weekly shock + noise (sd 1)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    g = rng.integers(0, groups, n_days)
    week = dates.to_period("W-SUN").astype(str)
    shocks = {w: rng.normal(0, week_sd) for w in pd.unique(week)} if week_sd else {}
    eff = effects or {}
    y = np.array([eff.get(int(k), 0.0) for k in g]) + np.array([shocks.get(w, 0.0) for w in week])
    y = y + rng.normal(0, 1, n_days)
    return pd.DataFrame({"date": dates, "g": g, "side": np.where(g % 2 == 0, "long", "short"), "y": y})
