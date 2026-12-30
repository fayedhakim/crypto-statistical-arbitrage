"""One completed-candle model and paper-trading cycle."""

from __future__ import annotations

from dataclasses import asdict
from typing import Sequence

import pandas as pd

from .collector import CandleCollector
from .config import ExecutionConfig, StrategyConfig
from .model import PCAMeanReversionModel, StrategySnapshot
from .paper import PaperBroker, PaperResult
from .signals import ThresholdSignalEngine
from .storage import MarketStore


class PaperTradingService:
    def __init__(
        self,
        store: MarketStore,
        collector: CandleCollector,
        strategy_config: StrategyConfig | None = None,
        execution_config: ExecutionConfig | None = None,
        granularity: int = 3600,
    ) -> None:
        self.store = store
        self.collector = collector
        self.strategy_config = strategy_config or StrategyConfig()
        self.model = PCAMeanReversionModel(self.strategy_config)
        self.broker = PaperBroker(store, execution_config)
        self.granularity = granularity

    def run_once(self, products: Sequence[str], earliest=None) -> tuple[StrategySnapshot, PaperResult]:
        interval = pd.Timedelta(seconds=self.granularity)
        latest = self.collector.completed_boundary(self.granularity) - interval
        self.collector.update(
            products,
            granularity=self.granularity,
            bootstrap_periods=self.strategy_config.lookback + 25,
            earliest=earliest,
        )
        prices = self.store.close_matrix(
            products,
            granularity=self.granularity,
            limit=self.strategy_config.lookback + 1,
            end=latest,
        )
        grid = pd.date_range(end=latest, periods=self.strategy_config.lookback + 1, freq=interval)
        prices = prices.reindex(grid)
        prices = prices.loc[:, prices.iloc[-1].notna()]
        try:
            snapshot = self.model.fit(prices)
        except ValueError as error:
            if str(error) != "at least two complete, non-constant assets are required":
                raise
            # Incremental updates can skip gaps before the most recent candle.
            # Refresh the same completed window once, before any paper fills.
            start = grid[0] if earliest is None else max(grid[0], earliest)
            if start > latest:
                raise
            print(f"Insufficient usable assets at {latest}. Refreshing candles for {list(products)}")
            self.collector.backfill(products, start, latest + interval, self.granularity)
            prices = self.store.close_matrix(
                products, self.granularity, len(grid), end=latest
            ).reindex(grid)
            snapshot = self.model.fit(prices.loc[:, prices.iloc[-1].notna()])
        _, held = self.store.load_paper_state(self.broker.config.initial_cash)
        quotes = self.collector.execution_quotes(list(snapshot.scores.index.union(held.index)))
        now = pd.Timestamp.now(tz="UTC")
        quotes = quotes.loc[
            (quotes["bid"] > 0) & (quotes["ask"] >= quotes["bid"])
            & (quotes["timestamp"] >= now - pd.Timedelta(minutes=5))
        ]
        with self.store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            self.broker = PaperBroker(self.store, self.broker.config, conn)
            if self.store.has_model_run(snapshot.timestamp, conn):
                result = self.broker.mark(now, quotes)
            else:
                prior = self.broker.positions.apply(lambda qty: 1 if qty > 0 else -1).astype(int)
                directions = ThresholdSignalEngine(self.strategy_config, prior).update(snapshot.scores)
                missing = directions[directions != 0].index.difference(quotes.index)
                if len(missing):
                    raise ValueError("Missing executable quotes for " + ", ".join(missing))
                last = conn.execute("SELECT MAX(timestamp) FROM model_runs").fetchone()[0]
                if last is not None and last > int(snapshot.timestamp.timestamp()):
                    raise ValueError("A newer live cycle already ran")
                result = self.broker.rebalance(now, directions, quotes, conn)
                self.store.save_model_run(snapshot, asdict(self.strategy_config), directions, conn)
        return snapshot, result
