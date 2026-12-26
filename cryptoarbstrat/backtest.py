"""Run a directional strategy over a dated universe in a historical database."""

from importlib import import_module
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .history import utc
from .model import PCAMeanReversionModel
from .config import StrategyConfig
from .signals import ThresholdSignalEngine
from .storage import MarketStore, _epoch


HISTORY_DB = Path("data/market/binance_history.sqlite3")
Strategy = Callable[[pd.DataFrame, pd.Series], pd.Series]


def pca_strategy(lookback: int) -> Strategy:
    config = StrategyConfig(lookback=lookback)
    model = PCAMeanReversionModel(config)

    def decide(history, directions):
        eligible = history.loc[:, history.iloc[-1].notna()]
        try:
            scores = model.fit(eligible).scores
        except ValueError:
            scores = pd.Series(dtype=float)
        return ThresholdSignalEngine(config, directions).update(scores)

    return decide


def run_backtest(store, run, start, end, lookback, strategy, capital, notional, costs):
    hour = pd.Timedelta(hours=1)
    if start >= end or start.floor(hour) != start or end.floor(hour) != end:
        raise ValueError("Use increasing UTC hourly timestamps and an exclusive end")
    with store.connect() as conn:
        periods = conn.execute(
            "SELECT start, end FROM history_periods WHERE run_id=? AND end>? AND start<? ORDER BY start",
            (run, _epoch(start), _epoch(end)),
        ).fetchall()
        selected = conn.execute(
            "SELECT start, symbol FROM history_members WHERE run_id=? ORDER BY rank", (run,)
        ).fetchall()
        prices = pd.read_sql_query(
            """SELECT timestamp, product_id, open, close FROM candles
               WHERE granularity=3600 AND timestamp>=? AND timestamp<?
                 AND product_id IN (SELECT symbol FROM history_members WHERE run_id=?)""",
            conn, params=(_epoch(start - (lookback + 1) * hour), _epoch(end), run),
        )
    cursor = _epoch(start)
    for left, right in periods:
        if left > cursor:
            break
        cursor = max(cursor, right)
    if cursor < _epoch(end):
        raise ValueError(f"Historical universe run {run!r} does not cover the entire test range")
    if prices.empty:
        raise ValueError("No hourly candles found for the selected range")
    by_period = {}
    for stamp, symbol in selected:
        by_period.setdefault(stamp, []).append(symbol)
    prices["timestamp"] = pd.to_datetime(prices["timestamp"], unit="s", utc=True)
    grid = pd.date_range(start - (lookback + 1) * hour, end, freq=hour, inclusive="left")
    closes = prices.pivot(index="timestamp", columns="product_id", values="close").reindex(grid)
    opens = prices.pivot(index="timestamp", columns="product_id", values="open").reindex(grid)
    held = pd.Series(dtype=float)
    marks = pd.Series(dtype=float)
    cash = capital
    equity, trades = [], []
    period = 0
    for offset, timestamp in enumerate(grid[lookback + 1:], start=lookback + 1):
        while _epoch(timestamp) >= periods[period][1]:
            period += 1
        members = by_period.get(periods[period][0], [])
        window = closes.iloc[offset - lookback - 1:offset].reindex(columns=members)
        prior = np.sign(held).reindex(members, fill_value=0).astype(int)
        targets = strategy(window, prior)
        if (
            not isinstance(targets, pd.Series) or targets.index.has_duplicates
            or not targets.index.isin(members).all() or not targets.isin((-1, 0, 1)).all()
        ):
            raise ValueError("Strategy must return unique universe symbols with directions -1, 0, or 1")
        assets = held.index.union(targets.index)
        current = held.reindex(assets, fill_value=0.0)
        bar_opens = opens.loc[timestamp].reindex(assets).dropna()
        direction = targets.reindex(bar_opens.index, fill_value=0)
        changes = (direction * notional / bar_opens - current.reindex(bar_opens.index))
        for symbol, quantity in changes[changes.abs() > 1e-12].items():
            price = float(bar_opens[symbol])
            cost = abs(quantity * price) * costs / 10_000
            cash -= quantity * price + cost
            current[symbol] += quantity
            trades.append((timestamp, symbol, quantity, price, cost))
        held = current[current.abs() > 1e-12]
        bar_closes = closes.loc[timestamp].dropna()
        marks = bar_closes.combine_first(marks).reindex(held.index)
        value = held * marks
        equity.append((timestamp + hour, cash, cash + value.sum(), value.abs().sum(),
                       int(held.index.difference(bar_closes.index).size)))
    return (
        pd.DataFrame(equity, columns=["timestamp", "cash", "equity", "gross_exposure", "stale_marks"]),
        pd.DataFrame(trades, columns=["timestamp", "symbol", "quantity", "price", "cost"]),
    )


def command_backtest(args):
    path = args.db or HISTORY_DB
    if not path.is_file():
        raise SystemExit(f"Historical database not found: {path}")
    if args.lookback < 3 or args.cash <= 0 or args.notional <= 0 or args.cost_bps < 0:
        raise SystemExit("Use a lookback of at least 3, positive capital and notional, and nonnegative costs")
    if args.strategy == "pca-ou":
        strategy = pca_strategy(args.lookback)
    else:
        module, separator, name = args.strategy.partition(":")
        if not separator or not module or not name:
            raise SystemExit("Specify pca-ou or a Python module:function")
        strategy = getattr(import_module(module), name)
    try:
        equity, trades = run_backtest(
            MarketStore(path), args.run, utc(args.start), utc(args.end), args.lookback,
            strategy, args.cash, args.notional, args.cost_bps,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    args.output_dir.mkdir(parents=True, exist_ok=False)
    equity.to_csv(args.output_dir / "equity.csv", index=False)
    trades.to_csv(args.output_dir / "trades.csv", index=False)
    final = equity["equity"].iloc[-1]
    print(f"Final equity ${final:,.2f} | return {final / args.cash - 1:+.2%} | "
          f"{len(trades)} fills | {(equity.stale_marks > 0).sum()} hours with stale marks")


def add_backtest_parser(subparsers):
    parser = subparsers.add_parser("backtest", help="replay a strategy over stored historical candles")
    parser.add_argument("--run", default="default")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True, help="exclusive UTC timestamp")
    parser.add_argument("--strategy", default="pca-ou", help="pca-ou or module:function")
    parser.add_argument("--lookback", type=int, default=240)
    parser.add_argument("--cash", type=float, default=100_000)
    parser.add_argument("--notional", type=float, default=2_500)
    parser.add_argument("--cost-bps", type=float, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.set_defaults(func=command_backtest)
