"""Command line: ``segmap demo`` (public BTC data → docs/) and ``segmap report file.csv``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .data import CLOSES_CSV, download, load_closes, toy_events
from .report import build, html_report
from .stats import Config, pooled, segment_map
from .walkforward import walk_forward

DEMO_NOTE = "Toy example, not a trading signal: it shows how the method reads a dataset, nothing more."


def demo_config() -> Config:
    return Config(
        outcome="ret_pct",
        segments=("weekday", "regime"),
        time="date",
        cluster="week",
        levels="all",
        q=0.10,
        min_n=30,
        min_clusters=8,
        n_boot=2000,
        seed=7,
    )


def demo_data(closes: pd.DataFrame) -> dict[str, object]:
    events = toy_events(closes)
    cfg = demo_config()
    smap = segment_map(events, cfg)
    wf = walk_forward(events, cfg, train="expanding", train_len="365D", test_len="91D")
    return build(
        events,
        smap,
        pooled(events, cfg),
        cfg,
        wf,
        title="BTCUSDT daily returns by weekday × trend regime",
        note=DEMO_NOTE,
        unit="%",
    )


#: fields that come from a bootstrap: allowed to move a little if the random stream differs between numpy versions
_BOOT = ("_lo", "_hi")


def compare(fresh: object, committed: object, path: str = "") -> list[str]:
    """Differences between a fresh demo build and the committed one (bootstrap bounds within 5 % of their scale)."""
    if isinstance(fresh, dict) and isinstance(committed, dict):
        if path.endswith("svg"):
            return []  # SVG coordinates follow the interval bounds; checked through the numbers
        if fresh.keys() != committed.keys():
            return [f"{path}: keys differ"]
        return [d for k in fresh for d in compare(fresh[k], committed[k], f"{path}.{k}")]
    if isinstance(fresh, list) and isinstance(committed, list):
        if len(fresh) != len(committed):
            return [f"{path}: length {len(committed)} -> {len(fresh)}"]
        return [d for i, (a, b) in enumerate(zip(fresh, committed, strict=True)) for d in compare(a, b, f"{path}[{i}]")]
    if path.endswith(_BOOT) and isinstance(fresh, float) and isinstance(committed, float):
        return [] if abs(fresh - committed) <= 0.05 * max(1.0, abs(committed)) else [f"{path}: {committed} -> {fresh}"]
    if path.endswith("markdown"):
        return []  # contains the bootstrap bounds as text; the rows are compared above
    return [] if fresh == committed else [f"{path}: {committed!r} -> {fresh!r}"]


def write_outputs(data: dict[str, object], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
    (out / "report.html").write_text(html_report(data))
    (out / "segment-map.md").write_text(str(data["markdown"]) + "\n")


def _report(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.file)
    cfg = Config(
        outcome=args.outcome,
        segments=tuple(s.strip() for s in args.segments.split(",") if s.strip()),
        time=args.time,
        cluster=args.cluster,
        method=args.method,
        block=args.block,
        levels=args.levels,
        alternative=args.alternative,
        pvalue=args.pvalue,
        q=args.q,
        min_n=args.min_n,
        min_clusters=args.min_clusters,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    smap = segment_map(df, cfg)
    wf = None
    if args.walk_forward:
        wf = walk_forward(df, cfg, train=args.train, train_len=args.train_len, test_len=args.test_len)
    data = build(df, smap, pooled(df, cfg), cfg, wf, title=args.title or f"Segment map: {Path(args.file).name}")
    print(data["markdown"])
    if wf is not None:
        s = data["walkforward"]["summary"]
        print(
            f"\nwalk-forward: selection n={s['selection']['n']} mean={s['selection']['mean']}"
            f" · baseline n={s['baseline']['n']} mean={s['baseline']['mean']}"
        )
    if args.html:
        Path(args.html).write_text(html_report(data))
    if args.json:
        Path(args.json).write_text(json.dumps(data, ensure_ascii=False) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="segmap", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="download daily BTCUSDT closes and write the demo into docs/")
    d.add_argument("--offline", action="store_true", help=f"use the committed {CLOSES_CSV} instead of downloading")
    d.add_argument("--out", default="docs")
    d.add_argument("--check", action="store_true", help="rebuild offline and compare with the committed docs/data.json")

    r = sub.add_parser("report", help="segment map of any CSV")
    r.add_argument("file")
    r.add_argument("--outcome", required=True)
    r.add_argument("--segments", required=True, help="comma-separated segment columns")
    r.add_argument("--time")
    r.add_argument("--cluster", default="week", help="day, week, month or a column name")
    r.add_argument("--method", choices=["cluster", "block"], default="cluster")
    r.add_argument("--block", type=int, default=5)
    r.add_argument("--levels", choices=["cross", "all"], default="cross")
    r.add_argument("--alternative", choices=["two-sided", "greater", "less"], default="two-sided")
    r.add_argument("--pvalue", choices=["t", "bootstrap"], default="t")
    r.add_argument("--q", type=float, default=0.10)
    r.add_argument("--min-n", type=int, default=30)
    r.add_argument("--min-clusters", type=int, default=8)
    r.add_argument("--n-boot", type=int, default=2000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--walk-forward", action="store_true")
    r.add_argument("--train", choices=["expanding", "rolling"], default="expanding")
    r.add_argument("--train-len", default="365D")
    r.add_argument("--test-len", default="91D")
    r.add_argument("--title")
    r.add_argument("--html")
    r.add_argument("--json")

    args = ap.parse_args(argv)
    if args.cmd == "report":
        return _report(args)
    closes = load_closes() if args.offline or args.check else download()
    data = demo_data(closes)
    if args.check:
        committed = json.loads((Path(args.out) / "data.json").read_text())
        diffs = compare(json.loads(json.dumps(data)), committed)
        missing = [f for f in ("index.html", "report.html", ".nojekyll") if not (Path(args.out) / f).exists()]
        for line in diffs[:20] + [f"missing {args.out}/{f}" for f in missing]:
            print(line)
        if diffs or missing:
            print("docs are out of date: run `segmap demo --offline`")
            return 1
        print(f"{args.out}/data.json is up to date")
        return 0
    write_outputs(data, Path(args.out))
    c = data["counts"]
    print(f"wrote {args.out}/data.json, report.html, segment-map.md · {data['events']} events · {c}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
