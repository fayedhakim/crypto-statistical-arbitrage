"""Bounded live market data and paper account reporting."""

from pathlib import Path

import pandas as pd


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


def export_live_report(store, folder, snapshot, result):
    folder.mkdir(parents=True, exist_ok=True)
    with store.connect() as conn:
        for name, column in (("paper_trades", "id"), ("equity_curve", "timestamp"), ("scores", "timestamp, product_id")):
            frame = pd.read_sql_query(f"SELECT * FROM {name} ORDER BY {column}", conn)
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
            frame.to_csv(folder / f"{name}.csv", index=False)
    result.positions.rename("quantity").to_csv(folder / "positions.csv", index_label="product_id")
    summary = (
        "# Coinbase paper account\n\n"
        f"Completed bar opened at {snapshot.timestamp.isoformat()}\n\n"
        f"- Equity ${result.equity:,.2f}\n"
        f"- Cash ${result.cash:,.2f}\n"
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
