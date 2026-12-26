import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cryptoarbstrat.backtest import run_backtest
from cryptoarbstrat.history import SCHEMA
from cryptoarbstrat.live_job import claim_live_store, prune_live_market_data
from cryptoarbstrat.storage import MarketStore


class LiveRetentionTests(unittest.TestCase):
    def test_pruning_old_market_data_preserves_account_and_rejects_history(self):
        with tempfile.TemporaryDirectory() as root:
            store = MarketStore(Path(root) / "live.sqlite3")
            claim_live_store(store)
            cutoff = pd.Timestamp("2025-01-08", tz="UTC")
            old = cutoff - pd.Timedelta(hours=1)
            rows = [[int(t.timestamp()), 99, 102, 100, 101, 8] for t in (old, cutoff)]
            store.upsert_candles("BTC-USD", 3600, rows)
            for t in (old, cutoff):
                store.upsert_quote("BTC-USD", t, 99, 101, 100, "test")
            with store.connect() as conn:
                conn.execute("INSERT INTO paper_state VALUES (1, 12345, ?)", (int(old.timestamp()),))
            self.assertEqual(prune_live_market_data(store, cutoff, cutoff),
                             {"candles_pruned": 1, "quotes_pruned": 1})
            self.assertEqual(store.status()["candles"], 1)
            self.assertEqual(store.load_paper_state(100_000)[0], 12345)
            history = MarketStore(Path(root) / "history.sqlite3")
            with history.connect() as conn:
                conn.executescript(SCHEMA)
            with self.assertRaisesRegex(ValueError, "Historical"):
                claim_live_store(history)


class ReplayTests(unittest.TestCase):
    def test_decision_window_excludes_execution_bar(self):
        with tempfile.TemporaryDirectory() as root:
            store = MarketStore(Path(root) / "history.sqlite3")
            start = pd.Timestamp("2025-01-08", tz="UTC")
            end = start + pd.Timedelta(hours=1)
            unix = int(start.timestamp())
            with store.connect() as conn:
                conn.executescript(SCHEMA)
                conn.execute("INSERT INTO history_periods VALUES ('test', ?, ?, '{}')", (unix, unix + 3600))
                conn.execute("INSERT INTO history_members VALUES ('test', ?, 1, 'BTCUSDT', 1, 4, 1)", (unix,))
            rows = [[unix + offset * 3600, 50, 210, 100, 200 if offset == 0 else 100, 1]
                    for offset in range(-4, 1)]
            store.upsert_candles("BTCUSDT", 3600, rows)

            def buy(history, prior):
                self.assertLess(history.index[-1], start)
                self.assertEqual(history.iloc[-1, 0], 100)
                self.assertEqual(prior["BTCUSDT"], 0)
                return pd.Series({"BTCUSDT": 1})

            equity, trades = run_backtest(store, "test", start, end, 3, buy, 1000, 100, 0)
            self.assertEqual(trades.iloc[0]["price"], 100)
            self.assertEqual(equity.iloc[0]["equity"], 1100)
