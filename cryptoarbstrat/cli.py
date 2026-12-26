"""Command-line interface for collection, scoring and paper trading."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .backtest import add_backtest_parser
from .coinbase import CoinbasePublicClient
from .collector import CandleCollector
from .history import add_history_parser
from .live_job import LIVE_DB, checkpoint_database, claim_live_store, export_live_report, prune_live_market_data
from .config import ExecutionConfig, StrategyConfig
from .live import CoinbaseTickerStream
from .model import PCAMeanReversionModel
from .service import PaperTradingService
from .signals import ThresholdSignalEngine
from .storage import MarketStore


DEFAULT_DB = Path("data/market/coinbase.sqlite3")


def _products(values: list[str]) -> list[str]:
    products = [value.strip().upper() for value in values if value.strip()]
    if not products:
        raise SystemExit("at least one product is required")
    return list(dict.fromkeys(products))


def _components(args: argparse.Namespace) -> tuple[MarketStore, CoinbasePublicClient, CandleCollector]:
    store = MarketStore(args.db)
    client = CoinbasePublicClient()
    return store, client, CandleCollector(client, store)


def command_products(args: argparse.Namespace) -> None:
    client = CoinbasePublicClient()
    print("\n".join(client.products(args.quote_currency)))


def command_backfill(args: argparse.Namespace) -> None:
    _store, _client, collector = _components(args)
    counts = collector.backfill(
        _products(args.products), args.start, args.end, args.granularity
    )
    print(json.dumps(counts, indent=2, sort_keys=True))


def command_update(args: argparse.Namespace) -> None:
    _store, _client, collector = _components(args)
    counts = collector.update(
        _products(args.products), args.granularity, args.bootstrap_periods
    )
    print(json.dumps(counts, indent=2, sort_keys=True))


def _strategy_config(args: argparse.Namespace) -> StrategyConfig:
    return StrategyConfig(
        lookback=args.lookback,
        n_components=args.components,
        variance_threshold=args.variance_threshold,
        max_components=args.max_components,
        max_half_life=args.max_half_life,
    )


def command_score(args: argparse.Namespace) -> None:
    store = MarketStore(args.db)
    products = _products(args.products)
    config = _strategy_config(args)
    prices = store.close_matrix(products, args.granularity, config.lookback + 1)
    snapshot = PCAMeanReversionModel(config).fit(prices)
    directions = ThresholdSignalEngine(config).update(snapshot.scores)
    output = pd.concat(
        [snapshot.scores, snapshot.half_lives, directions.rename("direction")], axis=1
    ).sort_values("s_score")
    print(output.to_string(float_format=lambda value: f"{value:.5f}"))


def command_paper_step(args: argparse.Namespace) -> None:
    store, _client, collector = _components(args)
    service = PaperTradingService(
        store=store,
        collector=collector,
        strategy_config=_strategy_config(args),
        execution_config=ExecutionConfig(
            initial_cash=args.initial_cash,
            position_notional=args.position_notional,
            fee_bps=args.fee_bps,
            slippage_bps=args.slippage_bps,
        ),
        granularity=args.granularity,
    )
    products = _products(args.products)
    retention = {}
    if args.command == "paper-live":
        if args.retention_days * 86400 < (args.lookback + 2) * args.granularity or args.quote_retention_days < 1:
            raise SystemExit("Retention must cover model warm-up and at least one day of quotes")
        if len(products) < 3:
            raise SystemExit("Use at least three Coinbase products for live PCA")
        claim_live_store(store)
        boundary = collector.completed_boundary(args.granularity)
        cutoff = boundary - pd.Timedelta(days=args.retention_days)
        # Historical data is kept by the separate research workflow.
        retention = prune_live_market_data(
            store, cutoff, boundary - pd.Timedelta(days=args.quote_retention_days)
        )
        snapshot, result = service.run_once(products, earliest=cutoff)
        export_live_report(store, args.report_dir, snapshot, result)
        checkpoint_database(store)
    else:
        snapshot, result = service.run_once(products)
    summary = {
        "model_timestamp": snapshot.timestamp.isoformat(),
        "eligible_assets": len(snapshot.eligible_assets),
        "components": len(snapshot.factor_loadings),
        "explained_variance": float(snapshot.explained_variance_ratio.sum()),
        "paper_timestamp": result.timestamp.isoformat(),
        "cash": result.cash,
        "equity": result.equity,
        "gross_exposure": result.gross_exposure,
        "trades": list(result.trades),
        **retention,
    }
    print(json.dumps(summary, indent=2))


def command_stream(args: argparse.Namespace) -> None:
    store = MarketStore(args.db)
    CoinbaseTickerStream(_products(args.products), store).run_forever()


def command_status(args: argparse.Namespace) -> None:
    print(json.dumps(MarketStore(args.db).status(), indent=2))


def add_strategy_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--lookback", type=int, default=240)
    parser.add_argument("--components", type=int, default=2)
    parser.add_argument("--variance-threshold", type=float)
    parser.add_argument("--max-components", type=int, default=10)
    parser.add_argument("--max-half-life", type=float, default=48.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cryptoarbstrat")
    parser.add_argument("--db", type=Path)
    parser.add_argument("--verbose", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)

    products = subparsers.add_parser("products", help="list public Coinbase products")
    products.add_argument("--quote-currency", default="USD")
    products.set_defaults(func=command_products)

    backfill = subparsers.add_parser("backfill", help="download completed candles")
    backfill.add_argument("products", nargs="+")
    backfill.add_argument("--start", required=True)
    backfill.add_argument("--end")
    backfill.add_argument("--granularity", type=int, default=3600)
    backfill.set_defaults(func=command_backfill)

    update = subparsers.add_parser("update", help="incrementally update candles")
    update.add_argument("products", nargs="+")
    update.add_argument("--granularity", type=int, default=3600)
    update.add_argument("--bootstrap-periods", type=int, default=400)
    update.set_defaults(func=command_update)

    score = subparsers.add_parser("score", help="score stored closing prices")
    score.add_argument("products", nargs="+")
    score.add_argument("--granularity", type=int, default=3600)
    add_strategy_arguments(score)
    score.set_defaults(func=command_score)

    paper = subparsers.add_parser("paper-step", help="update, score and simulate fills")
    live = subparsers.add_parser("paper-live", help="run a bounded live paper cycle and export results")
    for execution in (paper, live):
        execution.add_argument("products", nargs="+")
        execution.add_argument("--granularity", type=int, default=3600)
        execution.add_argument("--initial-cash", type=float, default=100_000)
        execution.add_argument("--position-notional", type=float, default=2_500)
        execution.add_argument("--fee-bps", type=float, default=5)
        execution.add_argument("--slippage-bps", type=float, default=0)
        add_strategy_arguments(execution)
        execution.set_defaults(func=command_paper_step)
    live.add_argument("--retention-days", type=int, default=30)
    live.add_argument("--quote-retention-days", type=int, default=2)
    live.add_argument("--report-dir", type=Path, default=Path("data/market/live_report"))

    stream = subparsers.add_parser("stream-quotes", help="store public ticker quotes")
    stream.add_argument("products", nargs="+")
    stream.set_defaults(func=command_stream)

    status = subparsers.add_parser("status", help="show database coverage and paper equity")
    status.set_defaults(func=command_status)
    add_history_parser(subparsers)
    add_backtest_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.db is None and args.command not in {"history", "backtest"}:
        args.db = LIVE_DB if args.command == "paper-live" else DEFAULT_DB
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    args.func(args)


if __name__ == "__main__":
    main()
