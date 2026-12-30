"""Bounded live market data and paper account reporting."""

import logging
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import requests


LIVE_DB = Path("data/market/coinbase_live.sqlite3")


def claim_live_store(store):
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "history_periods" in tables:
            raise ValueError("Historical databases cannot be used for live retention")
        if "live_database" not in tables:
            for table in ("candles", "quotes", "paper_state"):
                if conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
                    raise ValueError("Use a dedicated new database for live retention")
            conn.execute("CREATE TABLE live_database (version INTEGER NOT NULL)")
            conn.execute("INSERT INTO live_database VALUES (1)")


def prune_live_market_data(store, candle_cutoff, quote_cutoff):
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("SELECT version FROM live_database").fetchone()
        candles = conn.execute("DELETE FROM candles WHERE timestamp < ?", (int(candle_cutoff.timestamp()),))
        quotes = conn.execute("DELETE FROM quotes WHERE timestamp < ?", (int(quote_cutoff.timestamp()),))
        return {"candles_pruned": candles.rowcount, "quotes_pruned": quotes.rowcount}


def treasury_rate(now):
    """Latest published US one-month par yield, as a decimal annual rate."""
    for month in (now, now - pd.offsets.MonthBegin(1)):
        response = requests.get(
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml",
            params={"data": "daily_treasury_yield_curve",
                    "field_tdr_date_value_month": month.strftime("%Y%m")},
            timeout=8,
        )
        response.raise_for_status()
        observations = []
        for entry in ET.fromstring(response.content).findall("{*}entry"):
            date = entry.findtext(".//{*}NEW_DATE")
            value = entry.findtext(".//{*}BC_1MONTH")
            if date and value and date[:10] <= now.date().isoformat():
                rate = float(value) / 100
                if 0 <= rate < 1:
                    observations.append((date[:10], rate))
        if observations:
            return max(observations)
    raise ValueError("No published one-month yield")


def sweep(conn, timestamp, cash, equity, gross, observation, fee_bps, reserve):
    """Simulated liquid Treasury sweep. Keep the crypto-only ledger intact."""
    if not 0 <= fee_bps < 10000 or not math.isfinite(reserve) or reserve < 0:
        raise ValueError("Invalid Treasury cost or reserve")
    conn.execute("""CREATE TABLE IF NOT EXISTS treasury_curve (
        timestamp INTEGER PRIMARY KEY, rate_date TEXT, rate REAL, holding REAL,
        trade REAL, cost REAL, interest REAL, net_income REAL, cash REAL, equity REAL
    )""")
    previous = conn.execute(
        "SELECT timestamp, rate_date, rate, holding, net_income FROM treasury_curve "
        "ORDER BY timestamp DESC LIMIT 1"
    ).fetchone()
    if previous and timestamp <= previous[0]:
        return
    last, date, rate, holding, income = previous or (timestamp, None, 0., 0., 0.)
    # Apply only the previously known rate. Stop accruing on stale data.
    end = int(pd.Timestamp(date, tz="UTC").timestamp()) + 8 * 86400 if date else last
    interest = holding * rate * max(0, min(timestamp, end) - last) / (365 * 86400)
    income += interest
    if observation and (not date or observation[0] >= date):
        date, rate = observation
    if not date or timestamp >= int(pd.Timestamp(date, tz="UTC").timestamp()) + 8 * 86400:
        rate = 0.
    # Equity minus gross excludes short proceeds and reserves 100% short margin.
    available = max(0., min(cash, equity - gross) + income - reserve)
    fee = fee_bps / 10000
    trade = 0.
    if holding > available:
        trade = -min(holding, (holding - available) / (1 - fee))
    elif rate > 0 and available - holding >= 1000:
        trade = (available - holding) / (1 + fee)
    cost = abs(trade) * fee
    holding += trade
    income -= cost
    conn.execute("INSERT INTO treasury_curve VALUES (?,?,?,?,?,?,?,?,?,?)",
                 (timestamp, date, rate, holding, trade, cost, interest, income,
                  cash + income - holding, equity + income))


def export_live_report(store, folder, snapshot, result):
    folder.mkdir(parents=True, exist_ok=True)
    try:
        observation = treasury_rate(result.timestamp)
    except (requests.RequestException, ET.ParseError, ValueError) as error:
        logging.warning("Treasury feed unavailable, using stored rate if fresh: %s", error)
        observation = None
    with store.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT timestamp, cash, equity, gross_exposure FROM equity_curve "
            "ORDER BY timestamp DESC LIMIT 1"
        ).fetchone()
        if row is None:
            raise ValueError("Missing paper equity history")
        fee_bps = float(os.getenv("TREASURY_FEE_BPS", "1"))
        reserve = float(os.getenv("TREASURY_RESERVE_USD", "10000"))
        sweep(conn, *row, observation, fee_bps, reserve)
        curve = pd.read_sql_query("SELECT * FROM treasury_curve ORDER BY timestamp", conn)
        curve["timestamp"] = pd.to_datetime(curve["timestamp"], unit="s", utc=True)
        curve.to_csv(folder / "treasury_curve.csv", index=False)
        latest = curve.iloc[-1]
        for name, column in (("paper_trades", "id"), ("equity_curve", "timestamp"), ("scores", "timestamp, product_id")):
            frame = pd.read_sql_query(f"SELECT * FROM {name} ORDER BY {column}", conn)
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
            frame.to_csv(folder / f"{name}.csv", index=False)
    result.positions.rename("quantity").to_csv(folder / "positions.csv", index_label="product_id")
    summary = (
        "# Coinbase paper account\n\n"
        f"Completed bar opened at {snapshot.timestamp.isoformat()}\n\n"
        f"- Combined equity ${latest.equity:,.2f} at {latest.timestamp}\n"
        f"- Crypto-only equity ${row[2]:,.2f}\n"
        f"- Cash after sweep (includes collateral) ${latest.cash:,.2f}\n"
        f"- Simulated Treasury holding ${latest.holding:,.2f} at {latest.rate:.2%} "
        f"(rate date {latest.rate_date or 'unavailable'})\n"
        f"- Treasury trade (+buy / -sell) ${latest.trade:,.2f}, fee {fee_bps:g} bps per side\n"
        f"- Cumulative interest ${curve.interest.sum():,.2f}, trading costs "
        f"${curve.cost.sum():,.2f}, net ${latest.net_income:,.2f}\n"
        f"- Gross exposure ${result.gross_exposure:,.2f}\n"
        f"- Open positions {len(result.positions)}\n"
        f"- Simulated fills this cycle {len(result.trades)}\n"
    )
    (folder / "summary.md").write_text(summary, encoding="utf-8")


def checkpoint_database(store):
    with store.connect() as conn:
        busy, _, _ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    if busy:
        raise RuntimeError("Could not checkpoint live database for publication")
