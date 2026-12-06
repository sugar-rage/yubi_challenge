import csv
from pathlib import Path

import pytest

from src.data.csv_loader import CSVMarketDataError, load_csv_market_feed
from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.data.market_feed import MarketDataFeed


def _write_csv_from_feed(path: Path, feed, *, use_date: bool = True, use_day: bool = True) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for snap in feed.all_snapshots():
        for bar in snap.bars:
            row = {
                "instrument_id": bar.instrument_id,
                "open": str(bar.open),
                "high": str(bar.high),
                "low": str(bar.low),
                "close": str(bar.close),
                "volume": str(bar.volume),
                "regime": snap.regime.value,
                "cash_daily_return": str(snap.cash_daily_return),
            }
            if use_date:
                row["date"] = bar.calendar_date.isoformat()
            if use_day:
                row["trading_day"] = str(bar.trading_day)
            rows.append(row)

    fieldnames = []
    if use_date:
        fieldnames.append("date")
    if use_day:
        fieldnames.append("trading_day")
    fieldnames.extend(["instrument_id", "open", "high", "low", "close", "volume", "regime", "cash_daily_return"])

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_synthetic_feed_implements_market_data_feed_protocol():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=11, warmup_days=10, live_days=15)).generate()
    assert isinstance(feed, MarketDataFeed)


def test_csv_loader_roundtrip(tmp_path: Path):
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=15, live_days=10)).generate()
    csv_path = tmp_path / "market.csv"
    _write_csv_from_feed(csv_path, feed)

    loaded = load_csv_market_feed(csv_path, instruments=feed.instruments, warmup_days=15)
    assert loaded.total_days == 25
    assert loaded.warmup_days == 15
    assert loaded.all_snapshots() == feed.all_snapshots()


def test_csv_loader_rejects_missing_dates(tmp_path: Path):
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=5, live_days=5)).generate()
    csv_path = tmp_path / "gap.csv"
    rows = _write_csv_from_feed(csv_path, feed, use_date=True, use_day=False)
    # Remove all rows for day 3 to create a missing trading date.
    target_date = feed.all_snapshots()[3].calendar_date.isoformat()
    filtered = [r for r in rows if r["date"] != target_date]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(filtered[0].keys()))
        writer.writeheader()
        writer.writerows(filtered)

    with pytest.raises(CSVMarketDataError, match="Missing trading date"):
        load_csv_market_feed(csv_path, instruments=feed.instruments, warmup_days=5)


def test_csv_loader_rejects_duplicate_and_missing_instrument(tmp_path: Path):
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=5, live_days=5)).generate()
    csv_path = tmp_path / "dup.csv"
    rows = _write_csv_from_feed(csv_path, feed)
    # Duplicate first row
    dup_rows = rows + [rows[0]]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(dup_rows)

    with pytest.raises(CSVMarketDataError, match="duplicate"):
        load_csv_market_feed(csv_path, instruments=feed.instruments, warmup_days=5)

    # Drop one instrument on one day
    miss_path = tmp_path / "missing_inst.csv"
    miss_rows = rows[1:]
    with miss_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(miss_rows)

    with pytest.raises(CSVMarketDataError, match="Missing prices"):
        load_csv_market_feed(miss_path, instruments=feed.instruments, warmup_days=5)


def test_csv_loader_rejects_invalid_ohlc_nonpositive_nan_and_short_warmup(tmp_path: Path):
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=42, warmup_days=5, live_days=5)).generate()
    base_rows = _write_csv_from_feed(tmp_path / "base.csv", feed)

    # Non-positive price
    bad_price = [dict(r) for r in base_rows]
    bad_price[0]["close"] = "0"
    p1 = tmp_path / "zero_price.csv"
    with p1.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(bad_price[0].keys()))
        w.writeheader()
        w.writerows(bad_price)
    with pytest.raises(CSVMarketDataError, match="strictly positive"):
        load_csv_market_feed(p1, instruments=feed.instruments, warmup_days=5)

    # Non-finite price
    bad_nan = [dict(r) for r in base_rows]
    bad_nan[0]["close"] = "NaN"
    p2 = tmp_path / "nan_price.csv"
    with p2.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(bad_nan[0].keys()))
        w.writeheader()
        w.writerows(bad_nan)
    with pytest.raises(CSVMarketDataError, match="non-finite"):
        load_csv_market_feed(p2, instruments=feed.instruments, warmup_days=5)

    # Invalid OHLC: low > high
    bad_ohlc = [dict(r) for r in base_rows]
    bad_ohlc[0]["low"] = str(float(bad_ohlc[0]["high"]) + 5.0)
    p3 = tmp_path / "bad_ohlc.csv"
    with p3.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(bad_ohlc[0].keys()))
        w.writeheader()
        w.writerows(bad_ohlc)
    with pytest.raises(CSVMarketDataError, match="low > high"):
        load_csv_market_feed(p3, instruments=feed.instruments, warmup_days=5)

    # Insufficient warm-up history (10 days total <= 60 required warm-up)
    with pytest.raises(CSVMarketDataError, match="Insufficient warm-up"):
        load_csv_market_feed(tmp_path / "base.csv", instruments=feed.instruments, warmup_days=60)

