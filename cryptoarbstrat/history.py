"""Collect historical candles using dated, trailing-liquidity universes."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from math import ceil
from pathlib import Path
import re

import pandas as pd

from .archive import BinanceArchive
from .storage import MarketStore, _epoch


STABLE_BASES = set("BUSD DAI FDUSD GUSD PAX PYUSD RLUSD TUSD UST USTC USD1 USDC USDD USDP USDS USDT USDE".split())
SCHEMA = """
CREATE TABLE IF NOT EXISTS history_periods (
    run_id TEXT NOT NULL,
    start INTEGER NOT NULL,
    end INTEGER NOT NULL,
    config TEXT NOT NULL,
    PRIMARY KEY (run_id, start)
);
CREATE TABLE IF NOT EXISTS history_members (
    run_id TEXT NOT NULL,
    start INTEGER NOT NULL,
    rank INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    trailing_quote_volume REAL NOT NULL,
    warmup_bars INTEGER NOT NULL,
    period_bars INTEGER NOT NULL,
    PRIMARY KEY (run_id, start, rank),
    FOREIGN KEY (run_id, start) REFERENCES history_periods(run_id, start)
);
"""


def utc(value):
    stamp = pd.to_datetime(value, utc=True)
    if pd.isna(stamp):
        raise ValueError("A valid UTC date or timestamp is required")
    return stamp


def rank_windows(daily, start, end, rebalance_days, volume_days, top):
    min_days = ceil(0.8 * volume_days)
    for left in pd.date_range(start, end, freq=f"{rebalance_days}D", inclusive="left"):
        right = min(left + pd.Timedelta(days=rebalance_days), end)
        earliest = _epoch(left - pd.Timedelta(days=volume_days))
        cutoff = _epoch(left)
        previous_day = cutoff - 86_400
        ranked = []
        for symbol, volumes in daily.items():
            if volumes.get(previous_day, 0) <= 0:
                continue
            available = [volume for stamp, volume in volumes.items() if earliest <= stamp < cutoff and volume > 0]
            if len(available) >= min_days:
                ranked.append((symbol, sum(available)))
        yield left, right, sorted(ranked, key=lambda row: (-row[1], row[0]))[:top]


def merge_ranges(ranges):
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def collect(args, store, archive):
    start, end = utc(args.start), utc(args.end)
    if start != start.normalize() or end != end.normalize() or not start < end <= pd.Timestamp.now(tz="UTC").normalize():
        raise ValueError("Use UTC dates with start < end and end no later than today")
    if min(args.top, args.volume_days, args.rebalance_days, args.warmup_hours, args.workers) < 1:
        raise ValueError("Universe, window and worker settings must be positive")
    quote = args.quote.upper()
    if not re.fullmatch(r"[A-Z0-9]+", quote):
        raise ValueError("Invalid quote asset")
    symbols = [symbol.upper() for symbol in args.symbols] if args.symbols else archive.symbols(quote)
    if any(not re.fullmatch(r"[A-Z0-9]+", s) or not s.endswith(quote) or s == quote for s in symbols):
        raise ValueError(f"Provide Binance symbol names ending in {quote}")
    pool = sorted(set(symbols))
    candidates = [
        symbol for symbol in pool
        if symbol.removesuffix(quote) not in STABLE_BASES
    ]
    if not candidates:
        raise ValueError("No symbols remain in the candidate pool")
    config = json.dumps({
        "source": "binance_spot", "start": args.start, "end": args.end, "quote": quote,
        "top": args.top, "volume_days": args.volume_days, "rebalance_days": args.rebalance_days,
        "warmup_hours": args.warmup_hours, "symbols": sorted(set(args.symbols or [])),
    }, sort_keys=True)
    with store.connect() as conn:
        prior = conn.execute("SELECT config FROM history_periods WHERE run_id=? LIMIT 1", (args.run,)).fetchone()
    if prior and prior[0] != config:
        raise ValueError("This run name already has different settings. Choose another --run.")

    daily_start = start - pd.Timedelta(days=args.volume_days)
    last_rebalance = start + pd.Timedelta(
        days=((end - start).days - 1) // args.rebalance_days * args.rebalance_days
    )

    def daily_volume(symbol):
        return {row[0]: row[6] for row in archive.candles(symbol, "1d", daily_start, last_rebalance)}

    warmup = pd.Timedelta(hours=args.warmup_hours)
    print(f"Reading daily archives for {len(candidates)} {quote} markets", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        daily = dict(zip(candidates, workers.map(daily_volume, candidates)))
        periods = list(rank_windows(daily, start, end, args.rebalance_days, args.volume_days, args.top))
        ranges = defaultdict(list)
        for left, right, members in periods:
            for symbol, _ in members:
                ranges[symbol].append((left - warmup, right))
        print(f"Collecting hourly candles for {len(ranges)} selected markets across {len(periods)} periods", flush=True)

        def hourly(symbol):
            for left, right in merge_ranges(ranges[symbol]):
                rows = [row[:6] for row in archive.candles(symbol, "1h", left, right)]
                store.upsert_candles(symbol, 3600, rows)

        for _ in workers.map(hourly, ranges):
            pass

    short_periods = incomplete = 0
    with store.connect() as conn:
        # Serialize updates to a named run when two collectors finish together.
        conn.execute("BEGIN IMMEDIATE")
        prior = conn.execute("SELECT config FROM history_periods WHERE run_id=? LIMIT 1", (args.run,)).fetchone()
        if prior and prior[0] != config:
            raise ValueError("This run name already has different settings. Choose another --run.")
        for left, right, members in periods:
            lower, upper = _epoch(left), _epoch(right)
            short_periods += len(members) < args.top
            conn.execute("INSERT OR IGNORE INTO history_periods VALUES (?, ?, ?, ?)", (args.run, lower, upper, config))
            conn.execute("DELETE FROM history_members WHERE run_id=? AND start=?", (args.run, lower))
            for rank, (symbol, volume) in enumerate(members, 1):
                before, during = conn.execute(
                    """SELECT COUNT(CASE WHEN timestamp < ? THEN 1 END),
                              COUNT(CASE WHEN timestamp >= ? THEN 1 END)
                       FROM candles WHERE product_id=? AND granularity=3600 AND timestamp>=? AND timestamp<?""",
                    (lower, lower, symbol, _epoch(left - warmup), upper),
                ).fetchone()
                incomplete += before < args.warmup_hours or during < (upper - lower) // 3600
                conn.execute(
                    "INSERT INTO history_members VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (args.run, lower, rank, symbol, volume, before, during),
                )
    print(f"Saved {len(periods)} periods. {short_periods} below target size. "
          f"{incomplete} memberships have incomplete hourly coverage.")


def show(args, store):
    at = _epoch(utc(args.at))
    with store.connect() as conn:
        period = conn.execute(
            "SELECT start, end FROM history_periods WHERE run_id=? AND start<=? AND end>?",
            (args.run, at, at),
        ).fetchone()
        if period is None:
            raise ValueError(f"No universe for run {args.run!r} at {args.at}")
        start, end = period
        members = pd.read_sql_query(
            """SELECT rank, symbol, trailing_quote_volume, warmup_bars, period_bars
               FROM history_members WHERE run_id=? AND start=? ORDER BY rank""",
            conn, params=(args.run, start),
        )
        if args.basket_size and not members.empty:
            if args.hours < 3 or args.limit < 1:
                raise ValueError("Use at least three returns and a positive result limit")
            # Include only candles that had closed by the decision time.
            cutoff = at // 3600 * 3600
            lower = cutoff - (args.hours + 1) * 3600
            slots = ",".join("?" for _ in members.symbol)
            closes = pd.read_sql_query(
                f"""SELECT timestamp, product_id, close FROM candles WHERE granularity=3600
                    AND timestamp>=? AND timestamp<? AND product_id IN ({slots})""",
                conn, params=(lower, cutoff, *members.symbol),
            )
    print(f"Universe {_format_time(start)} to {_format_time(end)} UTC (end exclusive)")
    print(members.to_string(index=False))
    if not args.basket_size or members.empty:
        return
    panel = closes.pivot(index="timestamp", columns="product_id", values="close")
    panel = panel.reindex(range(lower, cutoff, 3600)).dropna(axis=1)
    returns = panel.div(panel.shift(1)).sub(1).iloc[1:]
    corr = returns.loc[:, returns.std() > 0].corr()
    baskets = [
        (group, sum(corr.at[a, b] for a, b in combinations(group, 2)))
        for group in combinations(corr.columns, args.basket_size)
    ]
    count = args.basket_size * (args.basket_size - 1) // 2
    print(f"Candidates ranked by mean hourly return correlation over {args.hours} completed bars")
    for group, score in sorted(baskets, key=lambda row: (-row[1], row[0]))[:args.limit]:
        print(f"{score / count: .5f}  {', '.join(group)}")
    if not baskets:
        print("Too few members with complete price windows and nonzero return variance.")


def _format_time(epoch):
    return pd.Timestamp(epoch, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")


def command_history(args):
    if args.db is None:
        args.db = Path("data/market/binance_history.sqlite3")
    store = MarketStore(args.db)
    with store.connect() as conn:
        conn.executescript(SCHEMA)
    try:
        if args.history_command == "collect":
            collect(args, store, BinanceArchive(args.cache))
        else:
            show(args, store)
    except ValueError as error:
        raise SystemExit(str(error)) from error


def add_history_parser(subparsers):
    history = subparsers.add_parser("history", help="collect and query historical research universes")
    history.set_defaults(func=command_history)
    commands = history.add_subparsers(dest="history_command", required=True)
    collector = commands.add_parser("collect")
    collector.add_argument("--start", required=True)
    collector.add_argument("--end", required=True, help="exclusive UTC date")
    collector.add_argument("--run", default="default")
    collector.add_argument("--quote", default="USDT")
    collector.add_argument("--symbols", nargs="+", help="candidate subset; default discovers archived markets")
    collector.add_argument("--top", type=int, default=40)
    collector.add_argument("--rebalance-days", type=int, default=7)
    collector.add_argument("--volume-days", type=int, default=30)
    collector.add_argument("--warmup-hours", type=int, default=241)
    collector.add_argument("--workers", type=int, default=6)
    collector.add_argument("--cache", type=Path, default=Path("data/market/binance_cache"))
    universe = commands.add_parser("universe")
    universe.add_argument("--at", required=True, help="UTC decision timestamp")
    universe.add_argument("--run", default="default")
    universe.add_argument("--basket-size", type=int, choices=(2, 3))
    universe.add_argument("--hours", type=int, default=240)
    universe.add_argument("--limit", type=int, default=20)
