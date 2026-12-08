"""The demo dataset: public daily BTCUSDT closes from data.binance.vision, and a toy event table built from them.

Source: https://data.binance.vision/ (Binance's public bulk dumps; no API key, no rate limit). Monthly zips are
cached in ``data/raw/`` (not committed); the compact ``data/btcusdt_1d.csv`` (date, close) is committed so the
demo and CI run offline.

The toy events are a **measurement example, not a trading signal**: the outcome is the next day's return, the
segments are the weekday of that day and whether the previous close was above its own 50-day average.
"""

from __future__ import annotations

import io
import os
import time
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd

URL = "https://data.binance.vision/data/spot/monthly/klines/{symbol}/1d/{symbol}-1d-{month}.zip"
RAW_DIR = Path("data/raw")
CLOSES_CSV = Path("data/btcusdt_1d.csv")
#: four years of events (Dec 2022 – Nov 2026) plus two months to warm up the 50-day average
FIRST_MONTH, LAST_MONTH = "2022-10", "2026-11"
#: optional fallback HTTPS proxy (env SEGMAP_PROXY), tried only when a direct download fails
PROXY = os.environ.get("SEGMAP_PROXY") or None
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def months(first: str = FIRST_MONTH, last: str = LAST_MONTH) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]


def _fetch(url: str, proxy: str | None) -> bytes:
    handlers = [urllib.request.ProxyHandler({"https": proxy, "http": proxy})] if proxy else []
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, headers={"User-Agent": "segment-map/0.1"})
    with opener.open(req, timeout=30) as r:
        return r.read()


def fetch(url: str, proxy: str | None = None, tries: int = 2) -> bytes:
    """Direct first; on failure retry through the proxy (if any)."""
    last: Exception | None = None
    for attempt in range(tries):
        for via in (None, proxy) if proxy else (None,):
            try:
                return _fetch(url, via)
            except Exception as exc:  # network errors differ by platform; any failure means "try the next route"
                last = exc
        time.sleep(1 + attempt)
    raise RuntimeError(f"download failed: {url}: {last}")


def read_klines(blob: bytes) -> pd.DataFrame:
    """Parse one monthly kline zip. Open times are milliseconds up to 2024 and microseconds from 2025."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, usecols=[0, 4], names=["open_time", "close"])
    if not str(df["open_time"].iloc[0]).isdigit():  # some dumps carry a header row
        df = df.iloc[1:].astype({"open_time": "int64", "close": "float64"}).reset_index(drop=True)
    ts = df["open_time"].astype("int64")
    unit = "us" if ts.iloc[0] > 10**14 else "ms"
    return pd.DataFrame({"date": pd.to_datetime(ts, unit=unit).dt.date, "close": df["close"].astype(float)})


def download(raw_dir: Path = RAW_DIR, out: Path = CLOSES_CSV, symbol: str = "BTCUSDT") -> pd.DataFrame:
    """Download (or reuse cached) monthly zips and write the compact closes CSV."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for m in months():
        path = raw_dir / f"{symbol}-1d-{m}.zip"
        if not path.exists():
            path.write_bytes(fetch(URL.format(symbol=symbol, month=m), proxy=PROXY))
        frames.append(read_klines(path.read_bytes()))
    closes = pd.concat(frames, ignore_index=True).drop_duplicates("date").sort_values("date")
    out.parent.mkdir(parents=True, exist_ok=True)
    closes.to_csv(out, index=False, float_format="%.2f")
    return closes


def load_closes(path: Path = CLOSES_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def toy_events(closes: pd.DataFrame, sma: int = 50, start: date = date(2022, 12, 1)) -> pd.DataFrame:
    """One event per day: its return in % (the outcome), its weekday and the trend regime known the day before.

    The regime uses closes up to and including the previous day only, so it is known before the outcome.
    """
    c = closes.sort_values("date").reset_index(drop=True)
    prev = c["close"].shift(1)
    avg = c["close"].rolling(sma).mean().shift(1)
    ev = pd.DataFrame(
        {
            "date": pd.to_datetime(c["date"]),
            "ret_pct": (c["close"] / prev - 1) * 100,
            "weekday": [WEEKDAYS[d.weekday()] for d in c["date"]],
            "regime": ["above SMA50" if p > a else "below SMA50" for p, a in zip(prev, avg, strict=True)],
        }
    )
    ev = ev[avg.notna().to_numpy() & (ev["date"] >= pd.Timestamp(start)).to_numpy()]
    ev["weekday"] = pd.Categorical(ev["weekday"], categories=WEEKDAYS, ordered=True)
    return ev.reset_index(drop=True)
