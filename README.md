<!-- segment-map · README styled per stanisic-dev README-STYLE.md -->
<p align="center">
  <a href="https://stanisic-dev.github.io/segment-map/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/media/banner-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/media/banner-light.png">
      <img alt="segment-map — Judge a signal by its segments, not the total" src="docs/media/banner-dark.png" width="100%">
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://github.com/stanisic-dev/segment-map/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/stanisic-dev/segment-map/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square"></a>
  <a href="https://github.com/stanisic-dev/segment-map/commits/main"><img alt="Version" src="https://img.shields.io/badge/version-0.1.0-ff8a3d?style=flat-square"></a>
  <a href="https://github.com/stanisic-dev/segment-map"><img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white"></a>
  <a href="https://stanisic-dev.github.io/segment-map/"><img alt="Live demo" src="https://img.shields.io/badge/demo-live-ff5a1f?style=flat-square&logo=googlechrome&logoColor=white"></a>
</p>

# segment-map

**Judge a signal by its segments, not the total**

A small Python library that judges a signal, a strategy or any stream of outcomes by its segments instead of its
pooled total. Give it a table of events with an outcome, a time and a few segment columns; it returns a segment map
with per-segment means, medians and hit rates, cluster bootstrap intervals, p-values corrected across all segments with
Benjamini–Hochberg, minimum-sample gates, and a walk-forward replay that picks segments on past data and scores them on
the next window. The output is a DataFrame, a markdown table and a self-contained HTML report with inline SVG charts.

<p align="center">
  <a href="https://stanisic-dev.github.io/segment-map/"><img alt="Open the live demo" src="https://img.shields.io/badge/%E2%96%B6%20%20Live%20demo-stanisic--dev.github.io%2Fsegment--map-ff5a1f?style=for-the-badge"></a>
</p>

A toy example on public daily BTCUSDT data: weekday ×
trend regime, the segment map, a forest plot of every interval and the walk-forward curve.

![demo](docs/demo.png)

## Background

This comes out of the research side of [Formion](https://formion.ai). For a long time I judged a signal the usual way:
add up every event and look at the total. That number is almost useless. A losing total can hide a segment that
works (shorts in a falling market, one group of assets, one session), and a winning total can hide a segment that
quietly loses and should be filtered out. So I started reading every result as a map: side × market regime × asset
group × timeframe, each cell with its own interval and its own verdict.

A map of thirty cells brings its own trap: test enough of them and something always looks good. The rules I ended up
with are the ones in this library. Intervals that respect dependence between events, a false-discovery correction
across every segment that was looked at, a minimum sample before a segment is judged at all, and a walk-forward test
of the whole selection process, because a segment picked by looking at all the data proves nothing until it holds on
data it has not seen. I pulled it out as a standalone package because none of it is specific to trading.

## How it works

```text
events (outcome, time, segment columns)
   │
   ├─► segments: every combination of the columns (levels="cross"), or every subset too (levels="all")
   │
   ├─► per segment: n, clusters, mean · median · hit rate, bootstrap intervals, p-value
   │        gate: n < min_n or clusters < min_clusters ──► "Collecting data" (not tested, not in the BH family)
   │
   ├─► Benjamini–Hochberg over the gated family ──► "Passed" / "Not significant"
   │
   └─► walk-forward: for each test window
            map on events before the window ──► segments that passed in the chosen direction
            events of the window in those segments ──► out-of-sample score vs every event of the window
```

- **Cluster bootstrap** (`bootstrap.py`). Events that share a cluster are resampled together. A cluster is a calendar
  day, week or month of the time column, or any column you name (a user id, a session, a trade group). If one bad
  week produced ten losing events, the bootstrap treats it as one bad draw, which is what it was. For a single time
  series without natural groups there is a circular **moving-block bootstrap**. Intervals are percentile intervals
  for the mean, the median and the hit rate; every run is seeded.
- **p-values**. By default a cluster-robust t-test of the same event-weighted mean the table shows (residuals summed
  per cluster, CR1 standard error, k − 1 degrees of freedom). Alternatively a null-centred bootstrap p-value.
  Two-sided, `greater` or `less`.
- **Benjamini–Hochberg** across all segments that passed the gates, with a configurable q. It controls the expected
  share of false discoveries among the segments that pass, which is the error you care about when you read a map.
- **Gates**. A segment with fewer than `min_n` events or `min_clusters` clusters is labelled *Collecting data*. It is
  never reported as passed and it does not enter the BH family, so a pile of tiny cells cannot dilute the rest.
- **Walk-forward** (`walkforward.py`). Expanding or rolling training windows, test windows of a fixed length. Before
  each window the map is rebuilt from earlier events only; segments that passed in the chosen direction form the
  selection. The result is the out-of-sample mean of the selection next to the pooled baseline of the same windows,
  with intervals, and a cumulative curve. A test shuffles every outcome after a window starts and checks that the
  selections up to that window do not change.
- **Report** (`report.py`). A markdown table, JSON-ready data and a single HTML file with a forest plot (every
  segment's interval against zero and the pooled mean) and the walk-forward curve. The SVG uses CSS classes, so it
  follows the light or dark theme of the page it sits in. No scripts, no fonts, no CDN.

## What the tests check

All on synthetic data where the truth is known:

- **False discoveries stay at q.** Twenty segments with zero mean, BH at q = 0.10: the share of runs with any false
  discovery is 0.12 over the 200 runs in the suite (within its noise; 0.109 over 1,000 runs off-line), against 0.87
  for raw p < 0.10. With four real segments among twenty, the measured FDR is 0.10 over 120 runs.
- **A planted segment passes** and its interval excludes zero; the null segments around it do not.
- **Gates**: a 10-event segment and a 50-event segment packed into two weeks are both *Collecting data*.
- **Coverage**: with strong weekly shocks the 95 % cluster interval covers the true mean in 92 % of 300 runs (the
  test accepts 88–99 %), while an event-level (iid) bootstrap on the same data covers 67 %.
- **No look-ahead** in the walk-forward (the shuffle test above) and in the demo features (a 10× move on a day does
  not change that day's regime label).

## The demo (toy example, not a trading signal)

The demo takes daily BTCUSDT closes from the public [data.binance.vision](https://data.binance.vision/) monthly dumps,
December 2022 to November 2026 (1,461 days). The outcome is the day's return in percent; the segments are the weekday
and whether the previous close was above its 50-day average. Weekly clusters, q = 0.10, `levels="all"` (7 weekdays,
2 regimes and their 14 crosses: 23 segments). It is a deliberately boring dataset chosen to show how the method reads
data, not to find anything.

On the full period the map passes two segments, *above SMA50* (+0.23 % a day, 834 days) and *Wednesday above
SMA50*, with BH-adjusted p of 0.054. The walk-forward then shows what that is worth: over 13 test windows of
about three months (the last one is four days), the segments selected on earlier data averaged +0.03 % a day [−0.15, +0.21] on 496 out-of-sample days,
against +0.07 % for every day of the same windows. The in-sample map found something; the selection process did not
carry it forward. That gap is exactly what the walk-forward is for. Returns are before any costs.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q --cov=segmap     # 45 tests, 99 % line coverage
segmap demo                 # download the monthly zips (cached in data/raw), rebuild docs/
                            # (set SEGMAP_PROXY=http://host:port to retry failed downloads through a proxy)
segmap demo --offline       # the same from the committed data/btcusdt_1d.csv
segmap report events.csv --outcome pnl --segments side,regime --time date --walk-forward --html report.html
```

```python
import pandas as pd
from segmap import Config, segment_map, walk_forward, pooled, build, html_report

events = pd.read_csv("events.csv", parse_dates=["date"])
cfg = Config(
    outcome="pnl",
    segments=("side", "regime"),
    time="date",
    cluster="week",
    levels="all",
    q=0.10,
    min_n=30,
    min_clusters=8,
    n_boot=2000,
    seed=1,
)

smap = segment_map(events, cfg)  # one row per segment, status column included
print(smap[["segment", "n", "mean", "mean_lo", "mean_hi", "p_adj", "status"]])

wf = walk_forward(events, cfg, train="expanding", train_len="365D", test_len="91D")
print(wf.summary["selection"]["mean"], wf.summary["baseline"]["mean"])

data = build(events, smap, pooled(events, cfg), cfg, wf, title="My signal")
open("report.html", "w").write(html_report(data))
```

`python tools/check_docs.py` rebuilds the demo from the committed CSV and fails if `docs/data.json` is out of date;
CI runs it on every push.

## Architecture

```mermaid
flowchart LR
  E["Events<br/>outcome · time · columns"] --> SG["segments<br/>cross / all subsets"]
  SG --> ST["stats.py + bootstrap.py<br/>cluster bootstrap · p-values"]
  ST --> GT{"min n / clusters?"}
  GT -- no --> CD["Collecting data"]
  GT -- yes --> BH["Benjamini–Hochberg"]
  BH --> RP["report.py<br/>self-contained HTML"]
  WF["walkforward.py"] --> RP
```


## Tech stack

- Python 3.11+
- NumPy, SciPy, pandas
- pytest + pytest-cov + ruff
- GitHub Actions, GitHub Pages demo (rebuilt and checked in CI)


## Project structure

```text
data/btcusdt_1d.csv
pyproject.toml
segmap/__init__.py
segmap/bootstrap.py
segmap/cli.py
segmap/data.py
segmap/report.py
segmap/stats.py
segmap/walkforward.py
tests/conftest.py
tests/test_bootstrap.py
tests/test_report_cli.py
tests/test_stats.py
tests/test_walkforward.py
tools/check_docs.py
docs/            the browser demo, served by GitHub Pages
```

## Limits

- **Multiple testing still bites.** BH controls the false discovery rate among the segments you put in the map. It
  knows nothing about the maps you built before this one, the segment columns you tried and dropped, or the
  thresholds you tuned. Decide the segments first, then look.
- **Regimes change.** A segment that passed on four years can stop working next quarter. The walk-forward measures how
  a selection rule would have done in the past, which is better evidence than an in-sample map, but it is still the
  past.
- **Small clusters.** With fewer than about 20 clusters in a segment, the bootstrap and the cluster-robust t both get
  optimistic. The default gate (8 clusters) is a floor, not a recommendation; raise it when you can.
- **Overlapping segments.** With `levels="all"` a marginal segment and its crosses share events, so their tests are
  correlated. BH stays valid under positive dependence of this kind, but the passed segments are not independent
  findings.
- The percentile bootstrap and the t-test can disagree at the margin (an interval that barely excludes zero with a
  p-value just above 0.05). They answer slightly different questions; use one consistently.
- The demo is a toy example, not a trading signal, and nothing here is investment advice.

## Contributing

Issues and pull requests are welcome. Please keep changes small and run the tests before opening a PR; a bug report with a failing input is the most useful thing you can send me.

## License

MIT

---

<p align="center">
  <a href="https://github.com/stanisic-dev"><img alt="stanisic-dev" src="docs/media/banner-mark.svg" width="28" height="28"></a><br>
  <sub>Part of the <a href="https://github.com/stanisic-dev"><b>stanisic-dev</b></a> portfolio · built by Stanišić in Belgrade · <a href="mailto:stanisic.dev@gmail.com">stanisic.dev@gmail.com</a></sub>
</p>
