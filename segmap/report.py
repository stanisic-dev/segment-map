"""Turn a segment map (and an optional walk-forward) into markdown, JSON-ready data and a self-contained HTML page.

The SVG charts use CSS classes and custom properties instead of fixed colours, so the same markup follows the
light/dark theme of whatever page it is embedded in. No scripts, no fonts, no CDN.
"""

from __future__ import annotations

import html
import math
from dataclasses import asdict

import numpy as np
import pandas as pd

from .stats import COLLECTING, NOT_SIGNIFICANT, PASSED, STATUSES, Config
from .walkforward import WalkForward, cumulative

_SLUG = {PASSED: "passed", NOT_SIGNIFICANT: "ns", COLLECTING: "collect"}


def _num(x: object, digits: int = 6) -> object:
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else round(float(x), digits)
    return x


def _fmt(x: float | None, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "–"
    return f"{x:+.{digits}f}" if digits else f"{x:.0f}"


def _p(x: float | None) -> str:
    if x is None or not math.isfinite(x):
        return "–"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def segment_rows(smap: pd.DataFrame) -> list[dict[str, object]]:
    keep = [
        "segment", "level", "n", "clusters", "mean", "mean_lo", "mean_hi", "median", "median_lo", "median_hi",
        "hit_rate", "hit_rate_lo", "hit_rate_hi", "p", "p_adj", "status",
    ]  # fmt: skip
    return [{k: _num(r[k]) for k in keep if k in r} for _, r in smap.iterrows()]


def markdown(rows: list[dict[str, object]], unit: str = "") -> str:
    """The segment map as a GitHub markdown table."""
    u = f" ({unit})" if unit else ""
    out = [
        f"| Segment | n | Clusters | Mean{u} [95 % CI] | Median{u} | Hit rate | p | BH p | Status |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        ci = f"[{_fmt(r.get('mean_lo'))}, {_fmt(r.get('mean_hi'))}]" if "mean_lo" in r else ""
        hit = r["hit_rate"]
        out.append(
            f"| {r['segment']} | {r['n']} | {r['clusters']} | {_fmt(r['mean'])} {ci} | {_fmt(r['median'])} | "
            f"{hit * 100:.1f} % | {_p(r['p'])} | {_p(r['p_adj'])} | {r['status']} |"
        )
    return "\n".join(out)


def _ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    span = hi - lo or 1.0
    raw = span / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step) * step
    return [round(first + i * step, 10) for i in range(int((hi - first) / step) + 1)]


def forest_svg(rows: list[dict[str, object]], null: float = 0.0, pooled: float | None = None, unit: str = "") -> str:
    """Per-segment mean with its interval, coloured by status; a solid line at the null, dashed at the pooled mean."""
    rows = [r for r in rows if r.get("mean_lo") is not None]
    width, left, right, top, row_h = 760, 250, 24, 28, 22
    height = top + row_h * max(1, len(rows)) + 34
    vals = [null] + [r["mean_lo"] for r in rows] + [r["mean_hi"] for r in rows]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.06 or 1.0
    lo, hi = lo - pad, hi + pad

    def x(v: float) -> float:
        return left + (v - lo) / (hi - lo) * (width - left - right)

    parts = [
        f'<svg class="sm-chart" viewBox="0 0 {width} {height}" role="img" aria-label="Mean per segment with '
        f'confidence intervals" xmlns="http://www.w3.org/2000/svg">'
    ]
    bottom = top + row_h * max(1, len(rows))
    for t in _ticks(lo, hi):
        parts.append(f'<line class="sm-grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 8}" y2="{bottom}"/>')
        parts.append(f'<text class="sm-tick" x="{x(t):.1f}" y="{bottom + 16}" text-anchor="middle">{t:g}</text>')
    parts.append(f'<line class="sm-null" x1="{x(null):.1f}" x2="{x(null):.1f}" y1="{top - 8}" y2="{bottom}"/>')
    if pooled is not None and math.isfinite(pooled):
        parts.append(
            f'<line class="sm-pooled" x1="{x(pooled):.1f}" x2="{x(pooled):.1f}" y1="{top - 8}" y2="{bottom}"/>'
        )
        parts.append(f'<text class="sm-tick" x="{x(pooled):.1f}" y="{top - 12}" text-anchor="middle">pooled</text>')
    for i, r in enumerate(rows):
        y = top + row_h * i + row_h / 2
        cls = _SLUG[str(r["status"])]
        name = html.escape(str(r["segment"]))
        tip = html.escape(
            f"{r['segment']}: mean {_fmt(r['mean'])} [{_fmt(r['mean_lo'])}, {_fmt(r['mean_hi'])}]{unit}, "
            f"n={r['n']}, BH p={_p(r['p_adj'])}, {r['status']}"
        )
        parts.append(f'<g class="sm-row {cls}"><title>{tip}</title>')
        parts.append(f'<text class="sm-label" x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{name}</text>')
        parts.append(
            f'<line class="sm-ci" x1="{x(r["mean_lo"]):.1f}" x2="{x(r["mean_hi"]):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>'
        )
        parts.append(f'<circle class="sm-dot" cx="{x(r["mean"]):.1f}" cy="{y:.1f}" r="4.5"/></g>')
    parts.append(
        f'<text class="sm-tick" x="{(left + width - right) / 2:.0f}" y="{height - 2}" text-anchor="middle">'
        f"mean{html.escape(' ' + unit if unit else '')} per event</text></svg>"
    )
    return "".join(parts)


def curve_svg(curve: dict[str, list], boundaries: list[str] | None = None, unit: str = "") -> str:
    """Cumulative out-of-sample score of the selection and of the pooled baseline through the test windows."""
    width, height, left, right, top, bottom = 1000, 300, 56, 16, 16, 34
    dates = pd.to_datetime(pd.Series(curve["dates"]))
    base, sel = curve["baseline"], curve["selection"]
    if not len(dates):
        return f'<svg class="sm-chart" viewBox="0 0 {width} 60" xmlns="http://www.w3.org/2000/svg"><text class="sm-tick" x="20" y="34">No walk-forward steps.</text></svg>'
    t0, t1 = dates.iloc[0].value, dates.iloc[-1].value
    span = (t1 - t0) or 1
    vals = [0.0, *base, *sel]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.06 or 1.0
    lo, hi = lo - pad, hi + pad

    def x(t: int) -> float:
        return left + (t - t0) / span * (width - left - right)

    def y(v: float) -> float:
        return top + (hi - v) / (hi - lo) * (height - top - bottom)

    parts = [
        f'<svg class="sm-chart" viewBox="0 0 {width} {height}" role="img" aria-label="Cumulative out-of-sample '
        f'score: selection against the pooled baseline" xmlns="http://www.w3.org/2000/svg">'
    ]
    for t in _ticks(lo, hi):
        parts.append(f'<line class="sm-grid" x1="{left}" x2="{width - right}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>')
        parts.append(f'<text class="sm-tick" x="{left - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    for b in boundaries or []:
        bx = x(pd.Timestamp(b).value)
        if left <= bx <= width - right:
            parts.append(f'<line class="sm-step" x1="{bx:.1f}" x2="{bx:.1f}" y1="{top}" y2="{height - bottom}"/>')
    parts.append(f'<line class="sm-null" x1="{left}" x2="{width - right}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    years = pd.date_range(dates.iloc[0].normalize(), dates.iloc[-1], freq="YS")
    for yr in years:
        parts.append(
            f'<text class="sm-tick" x="{x(yr.value):.1f}" y="{height - 12}" text-anchor="middle">{yr.year}</text>'
        )
    xs = [x(t.value) for t in dates]
    for cls, series in (("sm-base", base), ("sm-sel", sel)):
        pts = " ".join(f"{a:.1f},{y(b):.1f}" for a, b in zip(xs, series, strict=True))
        parts.append(f'<polyline class="{cls}" points="{pts}"/>')
    label = f"cumulative score{html.escape(' (' + unit + ')' if unit else '')}"
    parts.append(f'<text class="sm-tick" x="{left}" y="{top - 4}">{label}</text></svg>')
    return "".join(parts)


def build(
    df: pd.DataFrame,
    smap: pd.DataFrame,
    pooled_stats: dict[str, float],
    cfg: Config,
    wf: WalkForward | None = None,
    title: str = "Segment map",
    note: str = "",
    unit: str = "",
) -> dict[str, object]:
    """Everything a page needs, as plain JSON-ready data (charts included as SVG strings)."""
    rows = segment_rows(smap)
    conf = {k: _num(v) if not isinstance(v, tuple) else list(v) for k, v in asdict(cfg).items()}
    data: dict[str, object] = {
        "title": title,
        "note": note,
        "unit": unit,
        "config": conf,
        "events": len(df),
        "first": str(pd.to_datetime(df[cfg.time]).min().date()) if cfg.time else None,
        "last": str(pd.to_datetime(df[cfg.time]).max().date()) if cfg.time else None,
        "pooled": {k: _num(v) for k, v in pooled_stats.items()},
        "counts": {s: int((smap["status"] == s).sum()) if len(smap) else 0 for s in STATUSES},
        "segments": rows,
        "markdown": markdown(rows, unit),
    }
    svg = {"forest": forest_svg(rows, cfg.null, pooled_stats.get("mean"), unit)}
    if wf is not None and cfg.time:
        cum = cumulative(wf, cfg.time)
        curve = {
            "dates": [str(pd.Timestamp(t).date()) for t in cum[cfg.time]],
            "baseline": [round(float(v), 6) for v in cum["baseline"]],
            "selection": [round(float(v), 6) for v in cum["selection"]],
        }
        steps = [
            {
                "test_from": str(pd.Timestamp(s["test_from"]).date()),
                "test_to": str(pd.Timestamp(s["test_to"]).date()),
                "train_n": int(s["train_n"]),
                "test_n": int(s["test_n"]),
                "selected": list(s["selected"]),
                "selected_n": int(s["selected_n"]),
                "selected_mean": _num(s["selected_mean"]),
                "baseline_mean": _num(s["baseline_mean"]),
            }
            for _, s in wf.steps.iterrows()
        ]
        summary = {k: {kk: _num(vv) for kk, vv in v.items()} for k, v in wf.summary.items()}
        data["walkforward"] = {"steps": steps, "summary": summary, "curve": curve}
        svg["curve"] = curve_svg(curve, [s["test_from"] for s in steps], unit)
    data["svg"] = svg
    return data


CSS = """
:root { --bg:#ffffff; --fg:#1f2328; --muted:#59636e; --line:#d1d9e0; --soft:#f6f8fa; --accent:#0969da;
  --good:#1a7f37; --bad:#cf222e; --warn:#9a6700; --violet:#8250df; }
@media (prefers-color-scheme: dark) { :root { --bg:#0d1117; --fg:#e6edf3; --muted:#9198a1; --line:#30363d;
  --soft:#151b23; --accent:#4493f8; --good:#3fb950; --bad:#f85149; --warn:#d29922; --violet:#ab7df8; } }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
main { max-width:1100px; margin:0 auto; padding:28px 18px 48px; }
h1 { font-size:26px; margin:0 0 6px; } h2 { font-size:18px; margin:30px 0 6px; }
p { color:var(--muted); max-width:860px; }
.card { border:1px solid var(--line); border-radius:8px; background:var(--soft); padding:12px; overflow-x:auto; }
table { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }
th, td { padding:5px 7px; border-bottom:1px solid var(--line); text-align:right; white-space:nowrap; }
th:first-child, td:first-child, td.st { text-align:left; }
th { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
.passed { color:var(--good); } .ns { color:var(--muted); } .collect { color:var(--warn); }
svg.sm-chart { display:block; width:100%; height:auto; min-width:560px; font-size:12px; }
.sm-grid { stroke:var(--line); stroke-width:1; } .sm-step { stroke:var(--line); stroke-dasharray:2 4; }
.sm-null { stroke:var(--muted); stroke-width:1.2; } .sm-pooled { stroke:var(--violet); stroke-dasharray:5 4; stroke-width:1.2; }
.sm-tick { fill:var(--muted); } .sm-label { fill:var(--fg); }
.sm-row .sm-ci { stroke:currentColor; stroke-width:2.2; stroke-linecap:round; } .sm-row .sm-dot { fill:currentColor; }
.sm-row.passed { color:var(--good); } .sm-row.ns { color:var(--accent); } .sm-row.collect { color:var(--warn); }
.sm-base { fill:none; stroke:var(--muted); stroke-width:1.6; } .sm-sel { fill:none; stroke:var(--accent); stroke-width:2; }
"""


def html_report(data: dict[str, object]) -> str:
    """A single self-contained HTML file: summary, segment map table, forest plot, walk-forward curve."""
    esc = html.escape
    unit = str(data.get("unit") or "")
    rows = data["segments"]
    body = []
    for r in rows:
        ci = f"[{_fmt(r.get('mean_lo'))}, {_fmt(r.get('mean_hi'))}]" if r.get("mean_lo") is not None else ""
        body.append(
            f"<tr><td>{esc(str(r['segment']))}</td><td>{r['n']}</td><td>{r['clusters']}</td>"
            f"<td>{_fmt(r['mean'])} {ci}</td><td>{_fmt(r['median'])}</td><td>{r['hit_rate'] * 100:.1f} %</td>"
            f"<td>{_p(r['p'])}</td><td>{_p(r['p_adj'])}</td>"
            f'<td class="st {_SLUG[str(r["status"])]}">{esc(str(r["status"]))}</td></tr>'
        )
    cfg = data["config"]
    counts = data["counts"]
    pooled = data["pooled"]
    lead = (
        f"{data['events']} events"
        + (f" from {data['first']} to {data['last']}" if data.get("first") else "")
        + f". Pooled mean {_fmt(pooled.get('mean'))}{(' ' + unit) if unit else ''}"
        + (
            f" [{_fmt(pooled.get('mean_lo'))}, {_fmt(pooled.get('mean_hi'))}]"
            if pooled.get("mean_lo") is not None
            else ""
        )
        + f". {counts[PASSED]} passed, {counts[NOT_SIGNIFICANT]} not significant, {counts[COLLECTING]} collecting data"
        + f" (BH q = {cfg['q']}, gates n ≥ {cfg['min_n']} and ≥ {cfg['min_clusters']} clusters,"
        + f" {cfg['method']} bootstrap by {cfg['cluster']}, p from {cfg['pvalue']})."
    )
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{esc(str(data['title']))}</title><style>{CSS}</style></head><body><main>",
        f"<h1>{esc(str(data['title']))}</h1><p>{esc(lead)}</p>",
    ]
    if data.get("note"):
        parts.append(f"<p><strong>{esc(str(data['note']))}</strong></p>")
    parts += [
        "<h2>Segment map</h2><div class='card'><table><thead><tr><th>Segment</th><th>n</th><th>Clusters</th>",
        "<th>Mean [CI]</th><th>Median</th><th>Hit rate</th><th>p</th><th>BH p</th><th>Status</th></tr></thead>",
        f"<tbody>{''.join(body)}</tbody></table></div>",
        "<h2>Mean per segment</h2><div class='card'>",
        data["svg"]["forest"],
        "</div>",
    ]
    wf = data.get("walkforward")
    if wf:
        s = wf["summary"]
        sel, base = s["selection"], s["baseline"]
        parts += [
            "<h2>Walk-forward selection</h2>",
            f"<p>Each test window uses only segments that passed on earlier data. Selection: {sel['n']} events, mean "
            f"{_fmt(sel.get('mean'))}; baseline (every event in the same windows): {base['n']} events, mean "
            f"{_fmt(base.get('mean'))}. Grey: baseline, blue: selection (flat when nothing is selected).</p>",
            "<div class='card'>",
            data["svg"]["curve"],
            "</div>",
        ]
    parts.append("</main></body></html>")
    return "\n".join(parts)
