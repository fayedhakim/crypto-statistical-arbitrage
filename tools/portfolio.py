import pandas as pd

class Portfolio:
    """Mark prior holdings before executing one-unit orders at current quotes."""
    def __init__(self, scorer, s_bo=1.25, s_so=1.25,
                 s_bc=0.75, s_sc=0.5):

        self.scorer = scorer

        self.s_bo = s_bo
        self.s_so = s_so
        self.s_bc = s_bc
        self.s_sc = s_sc

        self.positions = pd.Series(
            0, index=self.scorer.prices.columns
        )

        self.signals = None
        self.signal_history = []
        self.pnl = None
        self.initial_capital = 100000
        self.portfolio_value = self.initial_capital
        self.hourly_returns = {}
        self.portfolio_history = {}

    def generate_signals(self, timestamp):
        universe = self.scorer.top_40.loc[timestamp].dropna().tolist()
        scores = self.scorer.s_scores.reindex(universe)
        positions = self.positions.loc[scores.index]

        signals = pd.Series(0, index=scores.index, name=timestamp)

        # Open long
        signals[(positions == 0) & (scores < -self.s_bo)] = 1

        # Open short
        signals[(positions == 0) & (scores > self.s_so)] = -1

        # Close long
        signals[(positions == 1) & (scores > -self.s_sc)] = -1

        # Close short
        signals[(positions == -1) & (scores < self.s_bc)] = 1

        # Exit dropped tokens and invalid fits at the next available quote.
        held = self.positions[self.positions != 0]
        exits = held.index.difference(scores.dropna().index)
        signals = signals.reindex(signals.index.union(exits, sort=False), fill_value=0)
        signals.loc[exits] = -held.loc[exits]
        signals.loc[self.scorer.prices.loc[timestamp, signals.index].isna()] = 0
        self.signals = signals
        self.signal_history.append(signals.copy())

        return signals

    def calculate_pnl(self, timestamp):
        current_prices = self.scorer.marks.loc[timestamp]

        previous_prices = self.scorer.marks.loc[
            timestamp - pd.Timedelta(hours=1)
        ]

        price_change = current_prices - previous_prices

        self.pnl = (self.positions * price_change).sum()
        self.hourly_returns[timestamp] = self.pnl / self.portfolio_value
        self.portfolio_value += self.pnl
        self.portfolio_history[timestamp] = self.portfolio_value
    
    def update_positions(self):
        self.positions.loc[self.signals.index] += self.signals

    def update(self, timestamp):
        self.calculate_pnl(timestamp)
        self.scorer.update(timestamp)
        self.generate_signals(timestamp)
        self.update_positions()

    def save_csv(self):
        folder = self.scorer.save_folder
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.signal_history).to_csv(folder / "trading_signal.csv", index_label="timestamp")