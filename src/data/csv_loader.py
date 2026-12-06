from __future__ import annotations

import csv
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path

from src.data.instrument_universe import default_instruments
from src.data.market_feed import HistoricalMarketFeed
from src.models.instrument import Instrument
from src.models.market import MarketBar, MarketDaySnapshot, MarketRegime


class CSVMarketDataError(ValueError):
    """Raised when an external market-data CSV fails schema or integrity validation."""


REQUIRED_PRICE_COLUMNS = ("instrument_id", "open", "high", "low", "close", "volume")


def _parse_finite_decimal(raw: str, field_name: str, row_num: int) -> Decimal:
    text = (raw or "").strip()
    if not text:
        raise CSVMarketDataError(f"Row {row_num}: missing value for '{field_name}'")
    try:
        value = Decimal(text)
    except InvalidOperation as exc:
        raise CSVMarketDataError(f"Row {row_num}: non-numeric '{field_name}' value '{raw}'") from exc
    if not value.is_finite():
        raise CSVMarketDataError(f"Row {row_num}: non-finite '{field_name}' value '{raw}'")
    return value


def load_csv_market_feed(
    csv_path: str | Path,
    instruments: tuple[Instrument, ...] | None = None,
    warmup_days: int = 60,
    default_cash_daily_return: Decimal = Decimal("0.00013889"),
    check_weekday_continuity: bool = True,
) -> HistoricalMarketFeed:
    """Load and strictly validate external OHLCV CSV market data.

    Documented CSV schema:
      - Required date key: either `trading_day` (0-based contiguous int) or `date` (ISO YYYY-MM-DD), or both.
      - Required columns: `instrument_id`, `open`, `high`, `low`, `close`, `volume`.
      - Optional columns: `regime` (`normal`/`rate_shock`/`crash`), `cash_daily_return`.

    Raises CSVMarketDataError on missing dates, duplicate records, missing instruments,
    non-positive prices, invalid OHLC relationships, non-finite values, or insufficient warm-up history.
    """
    path = Path(csv_path)
    if not path.exists():
        raise CSVMarketDataError(f"CSV file does not exist: {path}")

    inst_tuple = instruments or default_instruments()
    expected_ids = {inst.instrument_id for inst in inst_tuple}
    if not expected_ids:
        raise CSVMarketDataError("Instrument universe cannot be empty")

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise CSVMarketDataError("CSV file is empty or missing header row")
        fieldnames = {name.strip() for name in reader.fieldnames if name is not None}
        has_date_col = "date" in fieldnames
        has_day_col = "trading_day" in fieldnames
        if not has_date_col and not has_day_col:
            raise CSVMarketDataError("CSV must contain a 'date' or 'trading_day' column")
        missing_cols = [col for col in REQUIRED_PRICE_COLUMNS if col not in fieldnames]
        if missing_cols:
            raise CSVMarketDataError(f"CSV missing required columns: {missing_cols}")

        grouped_bars: dict[object, dict[str, tuple[MarketBar, MarketRegime, Decimal]]] = {}
        key_dates: dict[object, date | None] = {}
        key_days: dict[object, int | None] = {}

        for row_num, raw_row in enumerate(reader, start=2):
            row = {k.strip(): (v or "").strip() for k, v in raw_row.items() if k is not None}
            inst_id = row.get("instrument_id", "")
            if not inst_id:
                raise CSVMarketDataError(f"Row {row_num}: empty instrument_id")
            if inst_id not in expected_ids:
                raise CSVMarketDataError(f"Row {row_num}: unknown instrument_id '{inst_id}'")

            cal_date: date | None = None
            day_idx: int | None = None
            if has_date_col:
                raw_date = row.get("date", "")
                if not raw_date:
                    raise CSVMarketDataError(f"Row {row_num}: empty date")
                try:
                    cal_date = date.fromisoformat(raw_date)
                except ValueError as exc:
                    raise CSVMarketDataError(f"Row {row_num}: invalid ISO date '{raw_date}'") from exc
            if has_day_col:
                raw_day = row.get("trading_day", "")
                if not raw_day:
                    raise CSVMarketDataError(f"Row {row_num}: empty trading_day")
                try:
                    day_idx = int(raw_day)
                except ValueError as exc:
                    raise CSVMarketDataError(f"Row {row_num}: invalid integer trading_day '{raw_day}'") from exc
                if day_idx < 0:
                    raise CSVMarketDataError(f"Row {row_num}: trading_day must be non-negative")

            group_key = day_idx if has_day_col else cal_date
            if group_key in key_dates and key_dates[group_key] != cal_date:
                raise CSVMarketDataError(f"Row {row_num}: inconsistent date for trading_day {day_idx}")
            if group_key in key_days and key_days[group_key] != day_idx:
                raise CSVMarketDataError(f"Row {row_num}: inconsistent trading_day for date {cal_date}")
            key_dates[group_key] = cal_date
            key_days[group_key] = day_idx

            open_p = _parse_finite_decimal(row.get("open", ""), "open", row_num)
            high_p = _parse_finite_decimal(row.get("high", ""), "high", row_num)
            low_p = _parse_finite_decimal(row.get("low", ""), "low", row_num)
            close_p = _parse_finite_decimal(row.get("close", ""), "close", row_num)
            volume = _parse_finite_decimal(row.get("volume", ""), "volume", row_num)

            if min(open_p, high_p, low_p, close_p) <= Decimal("0"):
                raise CSVMarketDataError(f"Row {row_num}: prices must be strictly positive for {inst_id}")
            if volume < Decimal("0"):
                raise CSVMarketDataError(f"Row {row_num}: volume cannot be negative for {inst_id}")

            regime_raw = row.get("regime", "") or MarketRegime.NORMAL.value
            try:
                regime = MarketRegime(regime_raw.lower())
            except ValueError as exc:
                raise CSVMarketDataError(f"Row {row_num}: invalid regime '{regime_raw}'") from exc

            cash_ret = default_cash_daily_return
            if "cash_daily_return" in fieldnames and row.get("cash_daily_return", ""):
                cash_ret = _parse_finite_decimal(row["cash_daily_return"], "cash_daily_return", row_num)

            day_bucket = grouped_bars.setdefault(group_key, {})
            if inst_id in day_bucket:
                raise CSVMarketDataError(f"Row {row_num}: duplicate record for {inst_id} on {group_key}")

            try:
                bar = MarketBar(
                    trading_day=day_idx if day_idx is not None else 0,
                    calendar_date=cal_date,
                    instrument_id=inst_id,
                    open=open_p,
                    high=high_p,
                    low=low_p,
                    close=close_p,
                    volume=volume,
                )
            except ValueError as exc:
                raise CSVMarketDataError(f"Row {row_num}: {exc}") from exc

            day_bucket[inst_id] = (bar, regime, cash_ret)

    if not grouped_bars:
        raise CSVMarketDataError("CSV contains no data rows")

    sorted_keys = sorted(grouped_bars.keys())
    if has_day_col:
        expected_days = list(range(len(sorted_keys)))
        if sorted_keys != expected_days:
            raise CSVMarketDataError(
                f"Missing or non-contiguous trading_day entries: expected 0..{len(sorted_keys) - 1}"
            )
    elif check_weekday_continuity:
        prev_date = sorted_keys[0]
        for cur_date in sorted_keys[1:]:
            probe = prev_date + timedelta(days=1)
            while probe < cur_date:
                if probe.weekday() < 5:
                    raise CSVMarketDataError(f"Missing trading date detected between {prev_date} and {cur_date}: {probe}")
                probe += timedelta(days=1)
            prev_date = cur_date

    if len(sorted_keys) <= warmup_days:
        raise CSVMarketDataError(
            f"Insufficient warm-up history: found {len(sorted_keys)} days, require > {warmup_days} days"
        )

    snapshots: list[MarketDaySnapshot] = []
    for assigned_day, key in enumerate(sorted_keys):
        bucket = grouped_bars[key]
        missing_insts = sorted(expected_ids - set(bucket.keys()))
        if missing_insts:
            raise CSVMarketDataError(f"Missing prices on {key} for instruments: {missing_insts}")

        bars_ordered: list[MarketBar] = []
        regimes = set()
        cash_rets = set()
        for inst in inst_tuple:
            bar, regime, cash_ret = bucket[inst.instrument_id]
            regimes.add(regime)
            cash_rets.add(cash_ret)
            if bar.trading_day != assigned_day:
                bar = bar.model_copy(update={"trading_day": assigned_day})
            bars_ordered.append(bar)

        if len(regimes) > 1 or len(cash_rets) > 1:
            raise CSVMarketDataError(f"Inconsistent regime or cash_daily_return across instruments on {key}")

        snapshots.append(
            MarketDaySnapshot(
                trading_day=assigned_day,
                calendar_date=key_dates[key],
                regime=next(iter(regimes)),
                cash_daily_return=next(iter(cash_rets)),
                bars=tuple(bars_ordered),
            )
        )

    return HistoricalMarketFeed(
        instruments=inst_tuple,
        snapshots=tuple(snapshots),
        warmup_days=warmup_days,
    )

