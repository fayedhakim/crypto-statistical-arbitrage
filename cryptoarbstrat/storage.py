"""SQLite persistence for candles, quotes, model output and paper positions."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import pandas as pd

from .model import StrategySnapshot


SCHEMA = """
CREATE TABLE IF NOT EXISTS candles (
    product_id TEXT NOT NULL,
    granularity INTEGER NOT NULL,
    timestamp INTEGER NOT NULL,
    low REAL NOT NULL,
    high REAL NOT NULL,
    open REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    PRIMARY KEY (product_id, granularity, timestamp)
);
CREATE INDEX IF NOT EXISTS idx_candles_lookup
    ON candles(granularity, timestamp, product_id);

CREATE TABLE IF NOT EXISTS quotes (
    product_id TEXT NOT NULL,
    timestamp INTEGER NOT NULL,
    bid REAL,
    ask REAL,
    last REAL,
    source TEXT NOT NULL,
    PRIMARY KEY (product_id, timestamp)
);
CREATE INDEX IF NOT EXISTS idx_quotes_latest
    ON quotes(product_id, timestamp DESC);

CREATE TABLE IF NOT EXISTS model_runs (
    timestamp INTEGER PRIMARY KEY,
    config_json TEXT NOT NULL,
    component_count INTEGER NOT NULL,
    asset_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS scores (
    timestamp INTEGER NOT NULL,
    product_id TEXT NOT NULL,
    s_score REAL,
    half_life REAL,
    ar_coefficient REAL,
    target_direction INTEGER,
    PRIMARY KEY (timestamp, product_id)
);

CREATE TABLE IF NOT EXISTS paper_trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp INTEGER NOT NULL,
    product_id TEXT NOT NULL,
    quantity REAL NOT NULL,
    price REAL NOT NULL,
    fee REAL NOT NULL,
    target_direction INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_positions (
    product_id TEXT PRIMARY KEY,
    quantity REAL NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    cash REAL NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS equity_curve (
    timestamp INTEGER PRIMARY KEY,
    cash REAL NOT NULL,
    market_value REAL NOT NULL,
    equity REAL NOT NULL,
    gross_exposure REAL NOT NULL
);
"""


def _epoch(value: pd.Timestamp | str | int | float) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return int(stamp.timestamp())


class MarketStore:
    def __init__(self, path: str | Path = "data/market/coinbase.sqlite3") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(SCHEMA)

    def upsert_candles(self, product_id: str, granularity: int, candles: Sequence[Sequence[float]]) -> int:
        rows = [
            (
                product_id,
                int(granularity),
                int(row[0]),
                float(row[1]),
                float(row[2]),
                float(row[3]),
                float(row[4]),
                float(row[5]),
            )
            for row in candles
        ]
        if not rows:
            return 0
        with self.connect() as connection:
            before = connection.total_changes
            connection.executemany(
                """
                INSERT INTO candles
                    (product_id, granularity, timestamp, low, high, open, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id, granularity, timestamp) DO UPDATE SET
                    low=excluded.low, high=excluded.high, open=excluded.open,
                    close=excluded.close, volume=excluded.volume
                """,
                rows,
            )
            return connection.total_changes - before

    def latest_candle(self, product_id: str, granularity: int) -> int | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT MAX(timestamp) FROM candles WHERE product_id=? AND granularity=?",
                (product_id, int(granularity)),
            ).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def close_matrix(
        self,
        products: Sequence[str],
        granularity: int,
        limit: int,
        end: pd.Timestamp | str | int | None = None,
    ) -> pd.DataFrame:
        if not products:
            raise ValueError("products cannot be empty")
        placeholders = ",".join("?" for _ in products)
        end_epoch = _epoch(end) if end is not None else 2**63 - 1
        sql = f"""
            WITH recent AS (
                SELECT product_id, timestamp, close,
                       ROW_NUMBER() OVER (PARTITION BY product_id ORDER BY timestamp DESC) AS row_number
                FROM candles
                WHERE granularity=? AND timestamp<=? AND product_id IN ({placeholders})
            )
            SELECT product_id, timestamp, close FROM recent
            WHERE row_number<=?
            ORDER BY timestamp, product_id
        """
        params = [int(granularity), end_epoch, *products, int(limit)]
        with self.connect() as connection:
            frame = pd.read_sql_query(sql, connection, params=params)
        if frame.empty:
            return pd.DataFrame(columns=products, dtype=float)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
        return (
            frame.pivot(index="timestamp", columns="product_id", values="close")
            .sort_index()
            .reindex(columns=products)
        )

    def upsert_quote(
        self,
        product_id: str,
        timestamp: pd.Timestamp | str | int,
        bid: float | None,
        ask: float | None,
        last: float | None,
        source: str,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO quotes(product_id, timestamp, bid, ask, last, source)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(product_id, timestamp) DO UPDATE SET
                    bid=excluded.bid, ask=excluded.ask, last=excluded.last, source=excluded.source
                """,
                (product_id, _epoch(timestamp), bid, ask, last, source),
            )

    def latest_quotes(self, products: Sequence[str]) -> pd.DataFrame:
        if not products:
            return pd.DataFrame(columns=["bid", "ask", "last", "timestamp"])
        placeholders = ",".join("?" for _ in products)
        sql = f"""
            WITH ranked AS (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY product_id ORDER BY timestamp DESC) AS row_number
                FROM quotes WHERE product_id IN ({placeholders})
            )
            SELECT product_id, timestamp, bid, ask, last FROM ranked WHERE row_number=1
        """
        with self.connect() as connection:
            frame = pd.read_sql_query(sql, connection, params=list(products))
        if frame.empty:
            return pd.DataFrame(
                index=pd.Index(products, name="product_id"),
                columns=["timestamp", "bid", "ask", "last"],
                dtype=float,
            )
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], unit="s", utc=True)
        return frame.set_index("product_id").reindex(products)

    def save_model_run(
        self,
        snapshot: StrategySnapshot,
        config: Mapping[str, object],
        directions: pd.Series,
        connection: sqlite3.Connection | None = None,
    ) -> None:
        timestamp = _epoch(snapshot.timestamp)
        rows = []
        for product_id in snapshot.scores.index:
            values = (
                snapshot.scores.get(product_id),
                snapshot.half_lives.get(product_id),
                snapshot.ar_coefficients.get(product_id),
            )
            rows.append(
                (
                    timestamp,
                    product_id,
                    *[None if pd.isna(value) else float(value) for value in values],
                    int(directions.get(product_id, 0)),
                )
            )
        with (nullcontext(connection) if connection is not None else self.connect()) as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO model_runs
                    (timestamp, config_json, component_count, asset_count)
                VALUES (?, ?, ?, ?)
                """,
                (
                    timestamp,
                    json.dumps(dict(config), sort_keys=True),
                    len(snapshot.factor_loadings),
                    len(snapshot.eligible_assets),
                ),
            )
            connection.executemany(
                """
                INSERT OR REPLACE INTO scores
                    (timestamp, product_id, s_score, half_life, ar_coefficient, target_direction)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def has_model_run(self, timestamp: pd.Timestamp | str | int, connection=None) -> bool:
        with (nullcontext(connection) if connection is not None else self.connect()) as connection:
            row = connection.execute(
                "SELECT 1 FROM model_runs WHERE timestamp=?", (_epoch(timestamp),)
            ).fetchone()
        return row is not None

    def load_paper_state(self, initial_cash: float, connection=None) -> tuple[float, pd.Series]:
        with (nullcontext(connection) if connection is not None else self.connect()) as connection:
            state = connection.execute("SELECT cash FROM paper_state WHERE id=1").fetchone()
            rows = connection.execute(
                "SELECT product_id, quantity FROM paper_positions WHERE quantity != 0"
            ).fetchall()
        cash = float(state[0]) if state else float(initial_cash)
        positions = pd.Series({product: float(quantity) for product, quantity in rows}, dtype=float)
        return cash, positions

    def save_paper_state(
        self,
        timestamp: pd.Timestamp | str | int,
        cash: float,
        positions: pd.Series,
        trades: Sequence[Mapping[str, float | int | str]],
        quotes: pd.DataFrame,
        connection: sqlite3.Connection | None = None,
    ) -> None:
        ts = _epoch(timestamp)
        mids = (quotes["bid"] + quotes["ask"]) / 2
        aligned = positions.reindex(mids.index, fill_value=0.0)
        market_value = float((aligned * mids).sum())
        gross = float((aligned * mids).abs().sum())
        equity = float(cash + market_value)
        with (nullcontext(connection) if connection is not None else self.connect()) as connection:
            connection.execute(
                "INSERT OR REPLACE INTO paper_state(id, cash, updated_at) VALUES (1, ?, ?)",
                (float(cash), ts),
            )
            connection.execute("DELETE FROM paper_positions")
            connection.executemany(
                """
                INSERT INTO paper_positions(product_id, quantity, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(product_id) DO UPDATE SET
                    quantity=excluded.quantity, updated_at=excluded.updated_at
                """,
                [(product, float(quantity), ts) for product, quantity in positions.items()],
            )
            connection.executemany(
                """
                INSERT INTO paper_trades
                    (timestamp, product_id, quantity, price, fee, target_direction)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        ts,
                        trade["product_id"],
                        trade["quantity"],
                        trade["price"],
                        trade["fee"],
                        trade["target_direction"],
                    )
                    for trade in trades
                ],
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO equity_curve
                    (timestamp, cash, market_value, equity, gross_exposure)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ts, float(cash), market_value, equity, gross),
            )

    def status(self) -> dict[str, object]:
        with self.connect() as connection:
            candles = connection.execute("SELECT COUNT(*) FROM candles").fetchone()[0]
            products = connection.execute("SELECT COUNT(DISTINCT product_id) FROM candles").fetchone()[0]
            first, last = connection.execute("SELECT MIN(timestamp), MAX(timestamp) FROM candles").fetchone()
            equity = connection.execute(
                "SELECT timestamp, equity, gross_exposure FROM equity_curve ORDER BY timestamp DESC LIMIT 1"
            ).fetchone()
        return {
            "candles": candles,
            "products": products,
            "first_candle": pd.to_datetime(first, unit="s", utc=True).isoformat() if first else None,
            "last_candle": pd.to_datetime(last, unit="s", utc=True).isoformat() if last else None,
            "paper": None
            if equity is None
            else {
                "timestamp": pd.to_datetime(equity[0], unit="s", utc=True).isoformat(),
                "equity": equity[1],
                "gross_exposure": equity[2],
            },
        }
