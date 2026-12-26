"""Historical and incremental completed-candle collection."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Sequence

import pandas as pd

from .coinbase import CoinbasePublicClient
from .storage import MarketStore


class CandleCollector:
    def __init__(self, client: CoinbasePublicClient, store: MarketStore) -> None:
        self.client = client
        self.store = store

    @staticmethod
    def completed_boundary(granularity: int, now: pd.Timestamp | None = None) -> pd.Timestamp:
        current = now or pd.Timestamp(datetime.now(timezone.utc))
        current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")
        return current.floor(f"{granularity}s")

    def backfill(
        self,
        products: Sequence[str],
        start: pd.Timestamp | str,
        end: pd.Timestamp | str | None = None,
        granularity: int = 3600,
    ) -> dict[str, int]:
        upper = pd.Timestamp(end) if end is not None else self.completed_boundary(granularity)
        upper = upper.tz_localize("UTC") if upper.tzinfo is None else upper.tz_convert("UTC")
        lower = pd.Timestamp(start)
        lower = lower.tz_localize("UTC") if lower.tzinfo is None else lower.tz_convert("UTC")
        upper = min(upper, self.completed_boundary(granularity))
        counts: dict[str, int] = {}
        for product_id in products:
            count = 0
            for rows in self.client.iter_candles(product_id, lower, upper, granularity):
                count += self.store.upsert_candles(product_id, granularity, rows)
            counts[product_id] = count
        return counts

    def update(
        self,
        products: Sequence[str],
        granularity: int = 3600,
        bootstrap_periods: int = 400,
        earliest: pd.Timestamp | None = None,
    ) -> dict[str, int]:
        end = self.completed_boundary(granularity)
        counts: dict[str, int] = {}
        for product_id in products:
            latest = self.store.latest_candle(product_id, granularity)
            start = (
                pd.to_datetime(latest + granularity, unit="s", utc=True)
                if latest is not None
                else end - pd.Timedelta(seconds=bootstrap_periods * granularity)
            )
            if earliest is not None:
                start = max(start, earliest)
            if start >= end:
                counts[product_id] = 0
                continue
            counts[product_id] = self.backfill(
                [product_id], start=start, end=end, granularity=granularity
            )[product_id]
        return counts

    def refresh_quotes(self, products: Sequence[str]) -> int:
        count = 0
        for quote in self.client.tickers(products):
            self.store.upsert_quote(
                product_id=str(quote["product_id"]),
                timestamp=quote["timestamp"],
                bid=quote["bid"],
                ask=quote["ask"],
                last=quote["last"],
                source="coinbase_rest",
            )
            count += 1
        return count

    def execution_quotes(self, products: Sequence[str]) -> pd.DataFrame:
        """Use bid/ask snapshots fetched after computing the signal."""
        rows = []
        for quote in self.client.tickers(products):
            observed = pd.Timestamp.now(tz="UTC")
            self.store.upsert_quote(
                quote["product_id"], observed, quote["bid"], quote["ask"],
                quote["last"], "coinbase_rest",
            )
            rows.append({**quote, "timestamp": observed})
        if not rows:
            return pd.DataFrame(columns=["bid", "ask", "last", "timestamp"], dtype=float)
        return pd.DataFrame(rows).set_index("product_id").astype({"bid": float, "ask": float})
