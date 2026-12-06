from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Sequence

import numpy as np
from pydantic import Field, field_validator, model_validator

from .common import FrozenModel, as_decimal, validate_nonnegative_decimal, validate_positive_decimal
from .instrument import Instrument
from .portfolio import PriceBook, PriceQuote


class LookAheadError(ValueError):
    """Raised when an operation attempts to access market observations beyond as_of_day."""


class MarketRegime(StrEnum):
    NORMAL = "normal"
    RATE_SHOCK = "rate_shock"
    CRASH = "crash"


class InstrumentSpec(FrozenModel):
    """Tradable instrument together with Stage 2 simulation metadata."""

    instrument: Instrument
    starting_price: Decimal
    base_daily_volume: Decimal
    annual_expected_return: Decimal
    annual_volatility: Decimal
    description: str = Field(min_length=3, max_length=240)

    @field_validator("starting_price", "base_daily_volume", "annual_volatility", mode="before")
    @classmethod
    def _positive_fields(cls, value):
        return validate_positive_decimal(as_decimal(value))

    @field_validator("annual_expected_return", mode="before")
    @classmethod
    def _finite_return(cls, value):
        return as_decimal(value)

    @property
    def instrument_id(self) -> str:
        return self.instrument.instrument_id


class MarketBar(FrozenModel):
    """Validated OHLCV observation for one instrument on a trading day."""

    trading_day: int = Field(ge=0)
    calendar_date: date | None = None
    instrument_id: str = Field(min_length=1, max_length=64)
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal

    @field_validator("open", "high", "low", "close", mode="before")
    @classmethod
    def _positive_prices(cls, value):
        return validate_positive_decimal(as_decimal(value))

    @field_validator("volume", mode="before")
    @classmethod
    def _nonnegative_volume(cls, value):
        return validate_nonnegative_decimal(as_decimal(value))

    @model_validator(mode="after")
    def _validate_ohlc(self):
        if self.low > self.high:
            raise ValueError(f"Invalid OHLC bar for {self.instrument_id} day {self.trading_day}: low > high")
        if self.open < self.low or self.open > self.high:
            raise ValueError(f"Invalid OHLC bar for {self.instrument_id} day {self.trading_day}: open outside [low, high]")
        if self.close < self.low or self.close > self.high:
            raise ValueError(f"Invalid OHLC bar for {self.instrument_id} day {self.trading_day}: close outside [low, high]")
        return self


class MarketDaySnapshot(FrozenModel):
    """Complete market cross-section for a single trading day."""

    trading_day: int = Field(ge=0)
    calendar_date: date | None = None
    regime: MarketRegime
    cash_daily_return: Decimal
    bars: tuple[MarketBar, ...]

    @field_validator("cash_daily_return", mode="before")
    @classmethod
    def _finite_cash_return(cls, value):
        value = as_decimal(value)
        if value < Decimal("-0.05") or value > Decimal("0.05"):
            raise ValueError("Daily cash return out of plausible bounds")
        return value

    @field_validator("bars", mode="before")
    @classmethod
    def _bars_tuple(cls, value):
        return tuple(value or ())

    @model_validator(mode="after")
    def _unique_day_bars(self):
        if not self.bars:
            raise ValueError("MarketDaySnapshot must contain at least one MarketBar")
        seen: set[str] = set()
        for bar in self.bars:
            if bar.trading_day != self.trading_day:
                raise ValueError("All bars in MarketDaySnapshot must match snapshot trading_day")
            if bar.instrument_id in seen:
                raise ValueError(f"Duplicate MarketBar for {bar.instrument_id} on day {self.trading_day}")
            seen.add(bar.instrument_id)
        return self

    def bar_map(self) -> dict[str, MarketBar]:
        return {bar.instrument_id: bar for bar in self.bars}

    def close_map(self) -> dict[str, Decimal]:
        return {bar.instrument_id: bar.close for bar in self.bars}

    def to_price_book(self) -> PriceBook:
        return PriceBook(
            as_of_day=self.trading_day,
            quotes=tuple(
                PriceQuote(instrument_id=bar.instrument_id, price=bar.close, as_of_day=self.trading_day)
                for bar in self.bars
            ),
        )


class MarketView:
    """Temporal-isolation view exposing market data strictly through as_of_day.

    Only snapshots for trading days 0..as_of_day are stored inside the view so
    callers and agents cannot access future prices, volumes, returns, or regimes.
    """

    def __init__(
        self,
        as_of_day: int,
        warmup_days: int,
        instruments: tuple[Instrument, ...],
        snapshots_up_to_day: tuple[MarketDaySnapshot, ...],
    ) -> None:
        if as_of_day < 0:
            raise LookAheadError(f"as_of_day must be non-negative, got {as_of_day}")
        if not snapshots_up_to_day or len(snapshots_up_to_day) != as_of_day + 1:
            raise ValueError("MarketView must receive exact snapshots for days 0..as_of_day")
        for expected_day, snap in enumerate(snapshots_up_to_day):
            if snap.trading_day != expected_day:
                raise ValueError(f"Snapshot index mismatch: expected day {expected_day}, got {snap.trading_day}")

        self._as_of_day = as_of_day
        self._warmup_days = warmup_days
        self._instruments = tuple(instruments)
        self._instrument_ids = tuple(inst.instrument_id for inst in instruments)
        self._id_to_col = {inst_id: idx for idx, inst_id in enumerate(self._instrument_ids)}
        self._snapshots = tuple(snapshots_up_to_day)

        # Precompute immutable close and volume matrices strictly bounded to 0..as_of_day.
        closes = np.empty((len(self._snapshots), len(self._instrument_ids)), dtype=np.float64)
        volumes = np.empty((len(self._snapshots), len(self._instrument_ids)), dtype=np.float64)
        for t, snap in enumerate(self._snapshots):
            bmap = snap.bar_map()
            for j, inst_id in enumerate(self._instrument_ids):
                bar = bmap[inst_id]
                closes[t, j] = float(bar.close)
                volumes[t, j] = float(bar.volume)
        closes.setflags(write=False)
        volumes.setflags(write=False)
        self._closes = closes
        self._volumes = volumes

    @property
    def as_of_day(self) -> int:
        return self._as_of_day

    @property
    def warmup_days(self) -> int:
        return self._warmup_days

    @property
    def instruments(self) -> tuple[Instrument, ...]:
        return self._instruments

    @property
    def instrument_ids(self) -> tuple[str, ...]:
        return self._instrument_ids

    @property
    def current_regime(self) -> MarketRegime:
        return self._snapshots[self._as_of_day].regime

    @property
    def current_cash_daily_return(self) -> Decimal:
        return self._snapshots[self._as_of_day].cash_daily_return

    def _validate_day(self, day: int | None) -> int:
        target = self._as_of_day if day is None else day
        if target < 0:
            raise LookAheadError(f"Trading day must be non-negative, got {target}")
        if target > self._as_of_day:
            raise LookAheadError(
                f"Look-ahead violation: requested day {target} beyond MarketView as_of_day={self._as_of_day}"
            )
        return target

    def snapshot(self, day: int | None = None) -> MarketDaySnapshot:
        target = self._validate_day(day)
        return self._snapshots[target]

    def bar(self, instrument_id: str, day: int | None = None) -> MarketBar:
        target = self._validate_day(day)
        bmap = self._snapshots[target].bar_map()
        if instrument_id not in bmap:
            raise KeyError(f"Unknown instrument_id: {instrument_id}")
        return bmap[instrument_id]

    def closing_price(self, instrument_id: str, day: int | None = None) -> Decimal:
        return self.bar(instrument_id, day=day).close

    def closing_prices(self, day: int | None = None) -> dict[str, Decimal]:
        target = self._validate_day(day)
        return self._snapshots[target].close_map()

    def price_book(self, day: int | None = None) -> PriceBook:
        target = self._validate_day(day)
        return self._snapshots[target].to_price_book()

    def regime_history(self) -> tuple[MarketRegime, ...]:
        return tuple(snap.regime for snap in self._snapshots)

    def _column_indices(self, instrument_ids: Sequence[str] | None) -> list[int]:
        if instrument_ids is None:
            return list(range(len(self._instrument_ids)))
        cols: list[int] = []
        for inst_id in instrument_ids:
            if inst_id not in self._id_to_col:
                raise KeyError(f"Unknown instrument_id: {inst_id}")
            cols.append(self._id_to_col[inst_id])
        return cols

    def history_closes(
        self,
        instrument_ids: Sequence[str] | None = None,
        window: int | None = None,
    ) -> np.ndarray:
        cols = self._column_indices(instrument_ids)
        arr = self._closes[:, cols]
        if window is not None:
            if window <= 0:
                raise ValueError("window must be positive")
            arr = arr[-window:]
        return arr.copy()

    def history_volumes(
        self,
        instrument_ids: Sequence[str] | None = None,
        window: int | None = None,
    ) -> np.ndarray:
        cols = self._column_indices(instrument_ids)
        arr = self._volumes[:, cols]
        if window is not None:
            if window <= 0:
                raise ValueError("window must be positive")
            arr = arr[-window:]
        return arr.copy()

    def history_log_returns(
        self,
        instrument_ids: Sequence[str] | None = None,
        window: int | None = None,
    ) -> np.ndarray:
        cols = self._column_indices(instrument_ids)
        closes = self._closes[:, cols]
        if closes.shape[0] < 2:
            return np.empty((0, len(cols)), dtype=np.float64)
        returns = np.diff(np.log(closes), axis=0)
        if window is not None:
            if window <= 0:
                raise ValueError("window must be positive")
            returns = returns[-window:]
        return returns

    def history_simple_returns(
        self,
        instrument_ids: Sequence[str] | None = None,
        window: int | None = None,
    ) -> np.ndarray:
        cols = self._column_indices(instrument_ids)
        closes = self._closes[:, cols]
        if closes.shape[0] < 2:
            return np.empty((0, len(cols)), dtype=np.float64)
        returns = closes[1:] / closes[:-1] - 1.0
        if window is not None:
            if window <= 0:
                raise ValueError("window must be positive")
            returns = returns[-window:]
        return returns

