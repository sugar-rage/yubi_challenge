import pytest

from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.models.market import LookAheadError


def test_market_view_blocks_future_observations_and_out_of_range_days():
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=5, warmup_days=20, live_days=30)).generate()

    with pytest.raises(LookAheadError):
        feed.view(-1)
    with pytest.raises(LookAheadError):
        feed.view(50)

    view = feed.view(25)
    assert view.as_of_day == 25
    assert len(view.regime_history()) == 26
    assert view.history_closes().shape == (26, len(feed.instruments))
    assert view.history_log_returns().shape == (25, len(feed.instruments))

    # Future access must fail across every lookup method.
    for future_day in (26, 30, 49):
        with pytest.raises(LookAheadError):
            view.snapshot(future_day)
        with pytest.raises(LookAheadError):
            view.bar("EQ_LC_BROAD", day=future_day)
        with pytest.raises(LookAheadError):
            view.closing_price("EQ_LC_BROAD", day=future_day)
        with pytest.raises(LookAheadError):
            view.closing_prices(day=future_day)
        with pytest.raises(LookAheadError):
            view.price_book(day=future_day)

    # Historical access <= 25 succeeds and matches feed snapshots.
    assert view.closing_price("EQ_LC_BROAD", day=10) == feed.all_snapshots()[10].close_map()["EQ_LC_BROAD"]
    pb = view.price_book()
    assert pb.as_of_day == 25
    assert pb.price_map() == feed.all_snapshots()[25].close_map()

    # Internal view state does not even retain snapshots beyond day 25.
    assert len(view._snapshots) == 26

