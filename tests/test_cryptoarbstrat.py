from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from cryptoarbstrat.config import ExecutionConfig, StrategyConfig
from cryptoarbstrat.model import PCAMeanReversionModel
from cryptoarbstrat.paper import PaperBroker
from cryptoarbstrat.signals import ThresholdSignalEngine
from cryptoarbstrat.storage import MarketStore


class ModelTests(unittest.TestCase):
    @staticmethod
    def prices(periods: int = 301, assets: int = 6) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        market = rng.normal(0, 0.008, periods - 1)
        returns = np.column_stack(
            [
                (0.75 + i / 20) * market
                + rng.normal(0, 0.003 + i / 2000, periods - 1)
                for i in range(assets)
            ]
        )
        values = np.vstack([np.full(assets, 100.0), 100 * np.cumprod(1 + returns, axis=0)])
        return pd.DataFrame(
            values,
            index=pd.date_range("2024-01-01", periods=periods, freq="h", tz="UTC"),
            columns=[f"ASSET{i}-USD" for i in range(assets)],
        )

    def test_fixed_component_model_is_well_formed(self) -> None:
        snapshot = PCAMeanReversionModel(
            StrategyConfig(lookback=240, n_components=2, max_half_life=None)
        ).fit(self.prices())
        self.assertEqual(snapshot.factor_loadings.shape, (2, 6))
        self.assertEqual(snapshot.factor_weights.shape, (2, 6))
        np.testing.assert_allclose(
            snapshot.factor_loadings @ snapshot.factor_loadings.T,
            np.eye(2),
            atol=1e-10,
        )
        self.assertTrue((snapshot.eigenvalues.diff().dropna() <= 0).all())
        self.assertTrue((snapshot.explained_variance_ratio > 0).all())

    def test_dynamic_component_threshold(self) -> None:
        snapshot = PCAMeanReversionModel(
            StrategyConfig(
                lookback=240,
                variance_threshold=0.75,
                max_components=5,
                max_half_life=None,
            )
        ).fit(self.prices())
        self.assertGreaterEqual(snapshot.explained_variance_ratio.sum(), 0.75)
        self.assertLessEqual(len(snapshot.factor_loadings), 5)


class SignalTests(unittest.TestCase):
    def test_hysteresis_and_invalid_exit(self) -> None:
        engine = ThresholdSignalEngine(StrategyConfig())
        first = engine.update(pd.Series({"LONG": -1.5, "SHORT": 1.5, "FLAT": 0.0}))
        self.assertEqual(first.to_dict(), {"LONG": 1, "SHORT": -1, "FLAT": 0})
        held = engine.update(pd.Series({"LONG": -0.75, "SHORT": 1.0, "FLAT": 0.0}))
        self.assertEqual(held["LONG"], 1)
        self.assertEqual(held["SHORT"], -1)
        closed = engine.update(pd.Series({"LONG": -0.4, "SHORT": 0.5, "FLAT": np.nan}))
        self.assertEqual(closed.abs().sum(), 0)


class PersistenceAndExecutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.store = MarketStore(Path(self.temp.name) / "market.sqlite3")

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_candle_upsert_and_matrix(self) -> None:
        rows = [[1_700_000_000 + 3600 * i, 90, 110, 95, 100 + i, 5] for i in range(4)]
        self.store.upsert_candles("BTC-USD", 3600, rows)
        self.store.upsert_candles("BTC-USD", 3600, rows)
        matrix = self.store.close_matrix(["BTC-USD"], 3600, limit=3)
        self.assertEqual(len(matrix), 3)
        self.assertEqual(matrix.iloc[-1, 0], 103)
        self.assertEqual(self.store.status()["candles"], 4)

    def test_paper_round_trip_charges_spread_and_fees(self) -> None:
        broker = PaperBroker(
            self.store,
            ExecutionConfig(initial_cash=10_000, position_notional=1_000, fee_bps=10),
        )
        quote = pd.DataFrame(
            {"bid": [99.0], "ask": [101.0], "last": [100.0]}, index=["BTC-USD"]
        )
        opened = broker.rebalance(
            pd.Timestamp("2024-01-01", tz="UTC"), pd.Series({"BTC-USD": 1}), quote
        )
        self.assertEqual(len(opened.trades), 1)
        snapshot = PCAMeanReversionModel(
            StrategyConfig(lookback=240, max_half_life=None)
        ).fit(ModelTests.prices())
        self.store.save_model_run(
            snapshot,
            asdict(StrategyConfig(lookback=240, max_half_life=None)),
            pd.Series(0, index=snapshot.scores.index),
        )
        _, persisted = self.store.load_paper_state(10_000)
        self.assertIn("BTC-USD", persisted.index)
        closed = broker.rebalance(
            pd.Timestamp("2024-01-01 01:00", tz="UTC"),
            pd.Series({"BTC-USD": 0}),
            quote,
        )
        self.assertEqual(len(closed.positions), 0)
        self.assertLess(closed.equity, 10_000)
        marked = broker.mark(pd.Timestamp("2024-01-01 02:00", tz="UTC"), quote)
        self.assertEqual(marked.trades, ())
        self.assertEqual(marked.equity, closed.equity)


if __name__ == "__main__":
    unittest.main()
