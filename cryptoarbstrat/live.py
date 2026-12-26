"""Reconnectable public ticker stream for paper-execution quotes."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Sequence

from .storage import MarketStore

LOGGER = logging.getLogger(__name__)


class CoinbaseTickerStream:
    def __init__(
        self,
        products: Sequence[str],
        store: MarketStore,
        url: str = "wss://ws-feed.exchange.coinbase.com",
    ) -> None:
        if not products:
            raise ValueError("products cannot be empty")
        self.products = list(dict.fromkeys(products))
        self.store = store
        self.url = url
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def _on_open(self, socket: object) -> None:
        socket.send(
            json.dumps(
                {
                    "type": "subscribe",
                    "product_ids": self.products,
                    "channels": ["ticker", "heartbeat"],
                }
            )
        )

    def _on_message(self, _socket: object, message: str) -> None:
        payload = json.loads(message)
        if payload.get("type") != "ticker":
            return
        product_id = payload.get("product_id")
        if product_id not in self.products:
            return
        self.store.upsert_quote(
            product_id=product_id,
            timestamp=payload.get("time") or datetime.now(timezone.utc).isoformat(),
            bid=float(payload["best_bid"]) if payload.get("best_bid") else None,
            ask=float(payload["best_ask"]) if payload.get("best_ask") else None,
            last=float(payload["price"]) if payload.get("price") else None,
            source="coinbase_websocket",
        )

    @staticmethod
    def _on_error(_socket: object, error: object) -> None:
        LOGGER.warning("Coinbase WebSocket error: %s", error)

    def run_forever(self) -> None:
        try:
            import websocket
        except ImportError as exc:
            raise RuntimeError("install websocket-client to use the live stream") from exc
        delay = 1
        while not self._stop:
            app = websocket.WebSocketApp(
                self.url,
                on_open=self._on_open,
                on_message=self._on_message,
                on_error=self._on_error,
            )
            app.run_forever(ping_interval=20, ping_timeout=10)
            if self._stop:
                break
            LOGGER.warning("Coinbase stream disconnected; reconnecting in %s seconds", delay)
            time.sleep(delay)
            delay = min(delay * 2, 30)
