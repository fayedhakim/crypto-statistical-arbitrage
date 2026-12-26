"""Unauthenticated Coinbase Exchange market-data client."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Iterable, Iterator, Sequence

import pandas as pd
import requests


GRANULARITIES = {60, 300, 900, 3600, 21600, 86400}


class CoinbasePublicClient:
    """Small REST client with bounded retries and public-endpoint pacing."""

    def __init__(
        self,
        base_url: str = "https://api.exchange.coinbase.com",
        requests_per_second: float = 8.0,
        timeout: float = 20.0,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.minimum_interval = 1.0 / requests_per_second
        self.session = session or requests.Session()
        self.session.headers.update(
            {"User-Agent": "CryptoStatArb/2.0 (+research-paper-trading)"}
        )
        self._last_request = 0.0

    def _get(self, path: str, params: dict[str, object] | None = None) -> object:
        error: Exception | None = None
        for attempt in range(5):
            wait = self.minimum_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                response = self.session.get(
                    f"{self.base_url}{path}", params=params, timeout=self.timeout
                )
                self._last_request = time.monotonic()
                if response.status_code == 429 or response.status_code >= 500:
                    raise requests.HTTPError(
                        f"Coinbase returned {response.status_code}", response=response
                    )
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError) as exc:
                error = exc
                if attempt == 4:
                    break
                time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"Coinbase request failed for {path}") from error

    def products(self, quote_currency: str = "USD") -> list[str]:
        payload = self._get("/products")
        if not isinstance(payload, list):
            raise ValueError("unexpected Coinbase products response")
        products = []
        for item in payload:
            if (
                isinstance(item, dict)
                and item.get("quote_currency") == quote_currency
                and item.get("status", "online") == "online"
                and not item.get("trading_disabled", False)
            ):
                products.append(str(item["id"]))
        return sorted(products)

    def candles(
        self,
        product_id: str,
        start: pd.Timestamp | str,
        end: pd.Timestamp | str,
        granularity: int = 3600,
    ) -> list[list[float]]:
        if granularity not in GRANULARITIES:
            raise ValueError(f"granularity must be one of {sorted(GRANULARITIES)}")
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
        end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
        if end_ts <= start_ts:
            raise ValueError("end must be after start")
        if (end_ts - start_ts).total_seconds() > 300 * granularity:
            raise ValueError("a Coinbase candle request cannot exceed 300 buckets")
        payload = self._get(
            f"/products/{product_id}/candles",
            params={
                "start": start_ts.isoformat(),
                "end": end_ts.isoformat(),
                "granularity": granularity,
            },
        )
        if not isinstance(payload, list):
            raise ValueError("unexpected Coinbase candle response")
        rows = []
        lower, upper = int(start_ts.timestamp()), int(end_ts.timestamp())
        for row in payload:
            if isinstance(row, list) and len(row) >= 6 and lower <= int(row[0]) < upper:
                rows.append([float(value) for value in row[:6]])
        return sorted(rows, key=lambda row: row[0])

    def iter_candles(
        self,
        product_id: str,
        start: pd.Timestamp | str,
        end: pd.Timestamp | str,
        granularity: int = 3600,
    ) -> Iterator[list[list[float]]]:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
        end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
        step = pd.Timedelta(seconds=granularity * 300)
        cursor = start_ts.floor(f"{granularity}s")
        while cursor < end_ts:
            chunk_end = min(cursor + step, end_ts)
            yield self.candles(product_id, cursor, chunk_end, granularity)
            cursor = chunk_end

    def ticker(self, product_id: str) -> dict[str, object]:
        payload = self._get(f"/products/{product_id}/ticker")
        if not isinstance(payload, dict):
            raise ValueError("unexpected Coinbase ticker response")
        timestamp = payload.get("time") or datetime.now(timezone.utc).isoformat()
        return {
            "product_id": product_id,
            "timestamp": timestamp,
            "bid": float(payload["bid"]) if payload.get("bid") else None,
            "ask": float(payload["ask"]) if payload.get("ask") else None,
            "last": float(payload["price"]) if payload.get("price") else None,
        }

    def tickers(self, products: Sequence[str]) -> Iterable[dict[str, object]]:
        for product_id in products:
            yield self.ticker(product_id)
