import csv
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

from src.data.generator import MarketSimulationConfig, SyntheticMarketGenerator
from src.engine.covariance import TRADING_DAYS_PER_YEAR
from src.engine.simulator import PortfolioSimulator, export_simulation_outputs


def test_exported_reports_reconcile_end_to_end(tmp_path: Path):
    sim = PortfolioSimulator(seed=17, num_clients=6, warmup_days=60, live_days=25)
    result = sim.run()
    export_simulation_outputs(result, tmp_path)

    report = json.loads((tmp_path / "simulation_report.json").read_text(encoding="utf-8"))
    with (tmp_path / "client_performance.csv").open("r", encoding="utf-8") as f:
        client_rows = list(csv.DictReader(f))
    with (tmp_path / "daily_nav_history.csv").open("r", encoding="utf-8") as f:
        nav_rows = list(csv.DictReader(f))
    with (tmp_path / "transactions.csv").open("r", encoding="utf-8") as f:
        tx_rows = list(csv.DictReader(f))

    fin = report["financial"]
    comp = report["compliance"]

    # 1. Client-level results reconcile with aggregate summary
    assert abs(sum(float(r["initial_nav"]) for r in client_rows) - fin["aggregate_initial_nav"]) <= 0.02
    assert abs(sum(float(r["final_nav"]) for r in client_rows) - fin["aggregate_final_nav"]) <= 0.05
    assert abs(sum(float(r["total_transaction_costs"]) for r in client_rows) - fin["aggregate_transaction_costs"]) <= 0.05
    assert sum(int(r["final_unresolved_passive_breaches"]) for r in client_rows) == comp["unresolved_passive_breaches_final"]

    # 2. Transactions reconcile with ledger cash, costs, and client totals
    cash_by_client = {r["client_id"]: Decimal(str(r["initial_nav"])) for r in client_rows}
    fees_by_client = {r["client_id"]: Decimal("0") for r in client_rows}
    tx_counts = {r["client_id"]: 0 for r in client_rows}
    tx_notional = {r["client_id"]: Decimal("0") for r in client_rows}

    for tx in tx_rows:
        cid = tx["client_id"]
        assert tx["validation_receipt_id"]
        qty = Decimal(tx["quantity"])
        px = Decimal(tx["reference_price"])
        fee = Decimal(tx["commission"]) + Decimal(tx["spread"]) + Decimal(tx["slippage"])
        notional = qty * px
        fees_by_client[cid] += fee
        tx_counts[cid] += 1
        tx_notional[cid] += notional
        if tx["side"] == "sell":
            cash_by_client[cid] += notional - fee
        else:
            cash_by_client[cid] -= notional + fee
        assert cash_by_client[cid] == Decimal(tx["cash_after"])

    for r in client_rows:
        cid = r["client_id"]
        assert tx_counts[cid] == int(r["trades_executed"])
        assert abs(float(fees_by_client[cid]) - float(r["total_transaction_costs"])) <= 1e-4

    # 3. Daily NAV history returns & drawdowns reconcile with client summary
    by_client: dict[str, list[dict[str, str]]] = {}
    for row in nav_rows:
        by_client.setdefault(row["client_id"], []).append(row)

    for r in client_rows:
        cid = r["client_id"]
        series = sorted(by_client[cid], key=lambda x: int(x["trading_day"]))
        assert len(series) == 25
        init_nav = float(r["initial_nav"])
        assert abs(float(series[-1]["nav"]) - float(r["final_nav"])) <= 0.02
        assert abs(float(series[-1]["cash"]) - float(cash_by_client[cid])) <= 0.02

        peak = init_nav
        prev_nav = init_nav
        max_dd = 0.0
        rets = []
        navs_f = []
        for srow in series:
            cur_nav = float(srow["nav"])
            navs_f.append(cur_nav)
            ret = (cur_nav / prev_nav) - 1.0
            rets.append(ret)
            assert abs(ret - float(srow["daily_return"])) <= 1e-6
            peak = max(peak, cur_nav)
            dd = (peak - cur_nav) / peak
            assert abs(dd - float(srow["drawdown"])) <= 1e-5
            max_dd = max(max_dd, dd)
            prev_nav = cur_nav

        tot_ret = (navs_f[-1] / init_nav) - 1.0
        ann_ret = (1.0 + tot_ret) ** (TRADING_DAYS_PER_YEAR / 25) - 1.0
        ann_vol = float(np.std(np.asarray(rets), ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
        turnover = float(tx_notional[cid]) / (2.0 * float(np.mean(navs_f)))
        assert abs(tot_ret - float(r["total_return"])) <= 1e-6
        assert abs(ann_ret - float(r["annualized_return"])) <= 1e-6
        assert abs(ann_vol - float(r["annualized_volatility"])) <= 1e-6
        assert abs(max_dd - float(r["max_drawdown"])) <= 1e-5
        assert abs(turnover - float(r["turnover"])) <= 1e-5

    # 4. Benchmark matches equal-weight universe return
    feed = SyntheticMarketGenerator(MarketSimulationConfig(seed=17, warmup_days=60, live_days=25)).generate()
    snaps = feed.all_snapshots()
    start_c = snaps[59].close_map()
    end_c = snaps[-1].close_map()
    bench = float(np.mean([float(end_c[i.instrument_id] / start_c[i.instrument_id]) - 1.0 for i in feed.instruments]))
    assert abs(bench - fin["benchmark_total_return"]) <= 1e-8

