from .performance import Performance
from .portfolio import Portfolio
from .scorer import PortfolioScorer

class Simulator:
    """Coordinate one scoring and portfolio update per hour, then export the run."""
    def __init__(self):
        self.scorer = PortfolioScorer()
        self.portfolio = Portfolio(self.scorer)

    def simulate(self, testing_period):
        for i, timestamp in enumerate(testing_period):
            if i % 1000 == 0:
                print(i, timestamp, flush=True)
            self.portfolio.update(timestamp)

        self.scorer.save_csv()
        self.portfolio.save_csv()
        Performance(self.portfolio).generate()


