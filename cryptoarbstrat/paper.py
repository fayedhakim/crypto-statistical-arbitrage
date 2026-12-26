"""Persistent bid/ask paper execution; this module cannot place real orders."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import ExecutionConfig
from .storage import MarketStore


@dataclass(frozen=True)
class PaperResult:
    timestamp: pd.Timestamp
    cash: float
    equity: float
    gross_exposure: float
    positions: pd.Series
    trades: tuple[dict[str, float | int | str], ...]


class PaperBroker:
    """Move from current quantities to fixed-notional directional targets."""

    def __init__(self, store: MarketStore, config: ExecutionConfig | None = None, connection=None) -> None:
        self.store = store
        self.config = config or ExecutionConfig()
        self.cash, self.positions = store.load_paper_state(self.config.initial_cash, connection)

    def _execution_price(self, quantity: float, bid: float, ask: float) -> float:
        base = ask if quantity > 0 else bid
        slippage = self.config.slippage_bps / 10_000
        return base * (1 + slippage if quantity > 0 else 1 - slippage)

    def mark(self, timestamp: pd.Timestamp, quotes: pd.DataFrame) -> PaperResult:
        mids = (quotes["bid"] + quotes["ask"]) / 2
        missing = self.positions[self.positions != 0].index.difference(mids.dropna().index)
        if len(missing):
            raise ValueError("cannot mark held positions: " + ", ".join(missing))
        market_values = self.positions.reindex(mids.index, fill_value=0.0) * mids
        return PaperResult(
            timestamp=timestamp,
            cash=float(self.cash),
            equity=float(self.cash + market_values.sum()),
            gross_exposure=float(market_values.abs().sum()),
            positions=self.positions.copy(),
            trades=(),
        )

    def rebalance(
        self,
        timestamp: pd.Timestamp,
        directions: pd.Series,
        quotes: pd.DataFrame,
        connection=None,
    ) -> PaperResult:
        required = {"bid", "ask"}
        if not required.issubset(quotes.columns):
            raise ValueError("quotes must contain bid and ask columns")
        quote_frame = quotes.copy()
        quote_frame = quote_frame[(quote_frame["bid"] > 0) & (quote_frame["ask"] > 0)]
        quote_frame = quote_frame[quote_frame["ask"] >= quote_frame["bid"]]
        assets = self.positions.index.union(directions.index, sort=False)
        missing_held = self.positions[self.positions != 0].index.difference(quote_frame.index)
        if len(missing_held):
            raise ValueError(
                "cannot value held positions without current quotes: "
                + ", ".join(missing_held)
            )
        current = self.positions.reindex(assets, fill_value=0.0)
        target_direction = directions.reindex(assets, fill_value=0).astype(int)
        trades: list[dict[str, float | int | str]] = []

        for product_id in assets:
            if product_id not in quote_frame.index:
                continue
            bid = float(quote_frame.at[product_id, "bid"])
            ask = float(quote_frame.at[product_id, "ask"])
            mid = (bid + ask) / 2
            target_quantity = (
                int(target_direction[product_id]) * self.config.position_notional / mid
            )
            delta = target_quantity - float(current[product_id])
            if np.isclose(delta, 0.0, atol=1e-12):
                continue
            execution_price = self._execution_price(delta, bid, ask)
            notional = delta * execution_price
            fee = abs(notional) * self.config.fee_bps / 10_000
            self.cash -= notional + fee
            current[product_id] += delta
            trades.append(
                {
                    "product_id": product_id,
                    "quantity": float(delta),
                    "price": float(execution_price),
                    "fee": float(fee),
                    "target_direction": int(target_direction[product_id]),
                }
            )

        self.positions = current[current.abs() > 1e-12]
        self.store.save_paper_state(
            timestamp=timestamp,
            cash=self.cash,
            positions=self.positions,
            trades=trades,
            quotes=quote_frame,
            connection=connection,
        )
        marked = self.mark(timestamp, quote_frame)
        return PaperResult(
            timestamp=marked.timestamp,
            cash=marked.cash,
            equity=marked.equity,
            gross_exposure=marked.gross_exposure,
            positions=marked.positions,
            trades=tuple(trades),
        )
