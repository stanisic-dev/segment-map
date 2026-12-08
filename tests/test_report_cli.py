from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from conftest import make_events

from segmap import Config, build, cli, data, forest_svg, html_report, markdown, pooled, segment_map, walk_forward
from segmap.report import curve_svg

ROOT = Path(__file__).resolve().parents[1]


def _built(with_wf: bool = True) -> dict:
    df = make_events(n_days=900, groups=5, effects={1: 0.5}, seed=20)
    df.loc[df.index[:5], "g"] = 9  # a gated segment
    cfg = Config(outcome="y", segments=("g",), time="date", n_boot=200)
    wf = walk_forward(df, cfg, train_len="300D", test_len="120D") if with_wf else None
    return build(df, segment_map(df, cfg), pooled(df, cfg), cfg, wf, title="T <test>", note="toy", unit="R")


def test_build_and_html() -> None:
    d = _built()
    json.dumps(d)  # plain data
    assert d["counts"]["Collecting data"] == 1 and d["counts"]["Passed"] >= 1
    assert d["svg"]["forest"].startswith("<svg") and "sm-row passed" in d["svg"]["forest"]
    assert d["svg"]["curve"].count("<polyline") == 2
    page = html_report(d)
    assert (
        "T &lt;test&gt;" in page
        and "<script" not in page
        and "http" not in page.replace("http://www.w3.org/2000/svg", "")
    )
    assert "Walk-forward selection" in page and "Collecting data" in page
    md = d["markdown"].splitlines()
    assert md[0].startswith("| Segment") and len(md) == 2 + len(d["segments"])


def test_build_without_walk_forward() -> None:
    d = _built(with_wf=False)
    assert "walkforward" not in d and "curve" not in d["svg"]
    assert "Walk-forward" not in html_report(d)


def test_formatting_helpers() -> None:
    rows = [
        {
            "segment": "a",
            "n": 3,
            "clusters": 1,
            "mean": 0.5,
            "median": 0.1,
            "hit_rate": 0.5,
            "p": 0.0001,
            "p_adj": None,
            "status": "Collecting data",
        }
    ]
    out = markdown(rows)
    assert "<0.001" in out and "| – |" in out
    assert forest_svg(rows).count("sm-row") == 0  # rows without intervals are skipped
    assert "No walk-forward" in curve_svg({"dates": [], "baseline": [], "selection": []})
    flat = curve_svg({"dates": ["2024-01-01", "2024-01-02"], "baseline": [0, 0], "selection": [0, 0]}, ["2023-01-01"])
    assert "sm-step" not in flat and "<polyline" in flat


def test_cli_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    df = make_events(n_days=700, groups=3, effects={0: 0.6}, seed=21)
    f = tmp_path / "events.csv"
    df.to_csv(f, index=False)
    html, js = tmp_path / "r.html", tmp_path / "r.json"
    code = cli.main(
        ["report", str(f), "--outcome", "y", "--segments", "g, side", "--time", "date", "--levels", "all",
         "--n-boot", "100", "--walk-forward", "--html", str(html), "--json", str(js)]
    )  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "| g=0 | " in out and "walk-forward: selection" in out
    assert html.read_text().startswith("<!doctype html>")
    assert json.loads(js.read_text())["title"] == "Segment map: events.csv"
    assert cli.main(["report", str(f), "--outcome", "y", "--segments", "g", "--cluster", "side", "--n-boot", "50"]) == 0


@pytest.fixture(scope="module")
def demo() -> dict:
    """One offline demo build shared by the tests below (it is the slowest thing in the suite)."""
    return cli.demo_data(data.load_closes(ROOT / "data" / "btcusdt_1d.csv"))


def test_cli_demo_offline_matches_committed_docs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, demo: dict) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(cli, "demo_data", lambda closes: demo)
    assert cli.main(["demo", "--offline", "--out", str(tmp_path)]) == 0
    fresh = json.loads((tmp_path / "data.json").read_text())
    committed = json.loads((ROOT / "docs" / "data.json").read_text())
    assert (
        fresh["segments"] == committed["segments"]
        and fresh["walkforward"]["steps"] == committed["walkforward"]["steps"]
    )
    assert "Toy example, not a trading signal" in (tmp_path / "report.html").read_text()
    assert (tmp_path / "segment-map.md").read_text().startswith("| Segment")
    assert cli.main(["demo", "--check"]) == 0  # committed docs/ are current


def test_check_reports_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], demo: dict
) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(cli, "demo_data", lambda closes: demo)
    committed = json.loads((ROOT / "docs" / "data.json").read_text())
    committed["segments"][0]["n"] += 1
    committed["segments"][1]["mean_lo"] += 0.001  # tiny bootstrap drift is tolerated
    committed["segments"][2]["mean_hi"] += 5.0
    (tmp_path / "data.json").write_text(json.dumps(committed))
    assert cli.main(["demo", "--check", "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "segments[0].n" in out and "segments[2].mean_hi" in out and "segments[1]" not in out
    assert "missing" in out and "out of date" in out
    assert cli.compare({"a": 1}, {"b": 1}) == [": keys differ"]
    assert cli.compare([1], [1, 2]) == [": length 2 -> 1"]


def _zip(rows: list[str], name: str = "x.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, "\n".join(rows) + "\n")
    return buf.getvalue()


def test_read_klines_ms_us_and_header() -> None:
    ms = data.read_klines(_zip(["1700006400000,1,2,0,37000.5,9,1700092799999,0,0,0,0,0"]))
    us = data.read_klines(_zip(["1764547200000000,1,2,0,90000.25,9,1764633599999999,0,0,0,0,0"]))
    hdr = data.read_klines(
        _zip(["open_time,open,high,low,close,volume,close_time,a,b,c,d,e", "1700006400000,1,2,0,37000.5,9,1,0,0,0,0,0"])
    )
    assert str(ms["date"].iloc[0]) == "2023-11-15" and ms["close"].iloc[0] == 37000.5
    assert str(us["date"].iloc[0]) == "2025-12-01" and us["close"].iloc[0] == 90000.25
    assert hdr.equals(ms)


def test_download_with_cache_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str | None]] = []
    first = pd.Timestamp("2022-10-01")

    def fake(url: str, proxy: str | None) -> bytes:
        calls.append((url, proxy))
        if proxy is None and len(calls) == 1:
            raise OSError("direct route blocked")
        month = pd.Period(url.rsplit("-1d-", 1)[1][:7], "M")
        days = pd.date_range(month.start_time, month.end_time, freq="D")
        return _zip([f"{int(d.value // 1000)},0,0,0,{(d - first).days + 100},0,0,0,0,0,0,0" for d in days])

    monkeypatch.setattr(data, "_fetch", fake)
    monkeypatch.setattr(data, "PROXY", "http://proxy.example:3128")
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    out = tmp_path / "closes.csv"
    closes = data.download(raw_dir=tmp_path / "raw", out=out)
    assert calls[1][1] == data.PROXY  # retried through the proxy after the direct failure
    assert len(closes) == 1522 and out.exists()
    n = len(calls)
    data.download(raw_dir=tmp_path / "raw", out=out)
    assert len(calls) == n  # cached zips are reused
    ev = data.toy_events(data.load_closes(out))
    assert ev["date"].iloc[0] == pd.Timestamp("2022-12-01") and len(ev) == 1461
    assert (ev["regime"] == "above SMA50").all()  # a rising line sits above its average


def test_fetch_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(url: str, proxy: str | None) -> bytes:
        raise OSError("down")

    monkeypatch.setattr(data, "_fetch", broken)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError, match="download failed"):
        data.fetch("https://example.invalid/x.zip", proxy=None)


def test_toy_events_have_no_lookahead() -> None:
    closes = data.load_closes(ROOT / "data" / "btcusdt_1d.csv")
    ev = data.toy_events(closes)
    i = 300
    day = ev["date"].iloc[i].date()
    bumped = closes.copy()
    bumped.loc[bumped["date"] == day, "close"] *= 10  # a huge move on the event's own day
    again = data.toy_events(bumped)
    assert again["regime"].iloc[i] == ev["regime"].iloc[i]  # the regime was known before the day started
    assert again["ret_pct"].iloc[i] > ev["ret_pct"].iloc[i]
    assert list(ev["weekday"].cat.categories) == list(data.WEEKDAYS)
    assert ev["date"].min() == pd.Timestamp("2022-12-01") and ev["date"].max() == pd.Timestamp("2026-11-30")


def test_fetch_real_opener_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self) -> bytes:
            return b"ok"

    seen = {}

    class Opener:
        def open(self, req, timeout):
            seen["ua"] = req.get_header("User-agent")
            return Resp()

    monkeypatch.setattr(
        data.urllib.request, "build_opener", lambda *h: (seen.setdefault("handlers", len(h)), Opener())[1]
    )
    assert data._fetch("https://example.invalid/a", "http://proxy:1") == b"ok"
    assert seen["handlers"] == 1 and seen["ua"].startswith("segment-map")
