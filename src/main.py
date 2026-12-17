import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.simulator import Simulator
import pandas as pd

def main():
    testing_period = pd.date_range(
        start="2021-09-26 00:00:00",
        end="2022-09-25 23:00:00",
        freq="h",
        tz="UTC"
    )
    simulator = Simulator()
    simulator.simulate(testing_period)

if __name__ == "__main__":
    main()

