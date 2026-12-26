import unittest

import pandas as pd

from cryptoarbstrat.history import merge_ranges, rank_windows
from cryptoarbstrat.storage import _epoch


class HistoricalUniverseTests(unittest.TestCase):
    def test_rank_changes_without_using_same_day_or_future_volume(self):
        start = pd.Timestamp("2025-01-05", tz="UTC")
        day = pd.Timedelta(days=1)
        history = {
            "BTCUSDT": {_epoch(start + offset * day): 100 for offset in range(-2, 3)},
            "ETHUSDT": {
                _epoch(start - 2 * day): 20,
                _epoch(start - day): 20,
                _epoch(start): 1000,
            },
            "XRPUSDT": {_epoch(start): 10000},
        }
        windows = list(rank_windows(history, start, start + 2 * day, 1, 2, 1))
        self.assertEqual(windows[0][2], [("BTCUSDT", 200)])
        self.assertEqual(windows[1][2], [("ETHUSDT", 1020)])

    def test_overlapping_warmups_merge_but_distant_periods_remain_separate(self):
        self.assertEqual(merge_ranges([(1, 4), (8, 10), (3, 7), (10, 12)]), [(1, 7), (8, 12)])
