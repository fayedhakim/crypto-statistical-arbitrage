import pandas as pd
from pathlib import Path
import os

class Dataset:
    """Load UTC price and universe panels and prepare historical returns."""
    def __init__(self, M = 240, filter_threshold = 0.8):
        input_folder = Path(os.getenv("INPUT_FOLDER", Path(__file__).resolve().parents[1] / "data" / "inputs"))
        self.prices = self.load_data(Path(input_folder).joinpath('coin_all_prices_full.csv'))
        self.top_40 = self.load_data(Path(input_folder).joinpath('coin_universe_150K_40.csv'))
        self.filter_threshold = filter_threshold
        self.M = M
        self.window = None
        self.prices = self.prices.asfreq("h")
        self.prices = self.prices.where(self.prices > 0)
        self.marks = self.prices.ffill()
        self.returns = self.marks.pct_change(fill_method=None)
        self.coverage = self.prices.notna().rolling(M).mean().shift(1)

    @staticmethod
    def load_data(filepath):
        df = pd.read_csv(filepath)

        df['startTime'] = pd.to_datetime(df['startTime'], utc=True)

        return (
            df.drop(columns=['time'])
            .set_index('startTime')
            .sort_index()
        )

    def data_summary(self):
        # Helper function to understand data

        print("Prices of all coins across time:\n")
        print(self.prices.describe())
        print("----"*20)
        print("Top 40 coins across time:\n")
        print(self.top_40.describe())
        print("----"*20)

    def df_filter(self, timestamp):
        timestamp = pd.to_datetime(timestamp, utc=True, errors='raise')
        # Get current top 40 tokens
        tokens = self.top_40.loc[timestamp].dropna().tolist()

        # Coverage and return dates both span t-M through t-1.
        eligible = self.coverage.loc[timestamp, tokens] >= self.filter_threshold
        start = timestamp - pd.Timedelta(hours=self.M)
        end = timestamp - pd.Timedelta(hours=1)
        returns = self.returns.loc[start:end, eligible.index[eligible]].dropna(axis=1)
        self.window = returns.loc[:, returns.std() > 0]
        if len(self.window) != self.M or self.window.shape[1] < 3:
            raise ValueError(f"Insufficient data at {timestamp}")
        return self.window
