from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.models.instrument import Instrument
from src.models.market import LookAheadError, MarketDaySnapshot, MarketView


@runtime_checkable
class MarketDataFeed(Protocol):
    """Protocol for deterministic market-data sources consumed by Stage 2+."""

    @property
    def instruments(self) -> tuple[Instrument, ...]:
        ...

    @property
    def warmup_days(self) -> int:
        ...

    @property
    def total_days(self) -> int:
        ...

    @property
    def live_start_day(self) -> int:
        ...

    def view(self, as_of_day: int) -> MarketView:
        ...


class HistoricalMarketFeed:
    """In-memory immutable market feed backed by validated MarketDaySnapshots."""

    def __init__(
        self,
        instruments: tuple[Instrument, ...],
        snapshots: tuple[MarketDaySnapshot, ...],
        warmup_days: int = 60,
    ) -> None:
        if warmup_days < 0:
            raise ValueError("warmup_days must be non-negative")
        if not instruments:
            raise ValueError("HistoricalMarketFeed requires at least one instrument")
        if not snapshots:
            raise ValueError("HistoricalMarketFeed requires at least one daily snapshot")

        inst_ids = [inst.instrument_id for inst in instruments]
        if len(inst_ids) != len(set(inst_ids)):
            raise ValueError("Duplicate instrument_id in MarketDataFeed instruments")
        expected_id_set = set(inst_ids)

        for expected_day, snap in enumerate(snapshots):
            if snap.trading_day != expected_day:
                raise ValueError(
                    f"Snapshots must be contiguous starting at day 0; expected {expected_day}, got {snap.trading_day}"
                )
            snap_ids = {bar.instrument_id for bar in snap.bars}
            if snap_ids != expected_id_set:
                missing = sorted(expected_id_set - snap_ids)
                extra = sorted(snap_ids - expected_id_set)
                raise ValueError(
                    f"Instrument mismatch on trading day {expected_day}: missing={missing}, extra={extra}"
                )

        self._instruments = tuple(instruments)
        self._snapshots = tuple(snapshots)
        self._warmup_days = warmup_days

    @property
    def instruments(self) -> tuple[Instrument, ...]:
        return self._instruments

    @property
    def warmup_days(self) -> int:
        return self._warmup_days

    @property
    def total_days(self) -> int:
        return len(self._snapshots)

    @property
    def live_start_day(self) -> int:
        return self._warmup_days

    def all_snapshots(self) -> tuple[MarketDaySnapshot, ...]:
        """Return full series for simulation orchestration/auditing (never pass to agents)."""
        return self._snapshots

    def view(self, as_of_day: int) -> MarketView:
        """Return a temporal-isolated MarketView containing strictly days 0..as_of_day."""
        if as_of_day < 0:
            raise LookAheadError(f"as_of_day must be non-negative, got {as_of_day}")
        if as_of_day >= len(self._snapshots):
            raise LookAheadError(
                f"Requested day {as_of_day} exceeds available market history (total_days={len(self._snapshots)})"
            )
        return MarketView(
            as_of_day=as_of_day,
            warmup_days=self._warmup_days,
            instruments=self._instruments,
            snapshots_up_to_day=self._snapshots[: as_of_day + 1],
        )

