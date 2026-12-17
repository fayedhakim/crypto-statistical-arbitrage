"""Reconstruct the strategy from exported transactions and check output integrity."""
from tools.process_data import Dataset
from pathlib import Path
import os
import numpy as np
import pandas as pd


def verify():
    data = Dataset()
    folder = Path(os.getenv("OUTPUT_FOLDER", Path(__file__).resolve().parent / "data/outputs"))
    period = pd.date_range("2021-09-26", periods=8760, freq="h", tz="UTC")

    def read(name):
        df = pd.read_csv(folder / (name + ".csv"), index_col=0, parse_dates=True)
        assert df.index.equals(period) and df.columns.is_unique
        return df

    a, b = read("task1a_1"), read("task1a_2")
    assert a.notna().equals(b.notna())
    # Check both saved directions against independently computed correlation eigenpairs.
    for t in [period[0], period[12], pd.Timestamp("2022-04-15 20:00", tz="UTC"), period[-1]]:
        corr = data.df_filter(t).corr()
        eigenvalues = np.linalg.eigvalsh(corr)
        for j, matrix in enumerate((a, b), 1):
            v = matrix.loc[t, corr.columns].to_numpy()
            np.testing.assert_allclose(corr.to_numpy() @ v, eigenvalues[-j]*v, atol=1e-7)
    for v in [a, b]:
        np.testing.assert_allclose((v**2).sum(axis=1), 1, atol=1e-9)
    np.testing.assert_allclose((a*b).sum(axis=1), 0, atol=1e-9)
    trades = read("trading_signal")
    for tokens, signals in zip(data.top_40.loc[period].values, trades.values):
        assert set(pd.Series(tokens).dropna()).issubset(trades.columns[pd.notna(signals)])
    trades = trades.fillna(0)
    assert trades.isin([-1, 0, 1]).all().all()
    units = trades.cumsum()
    assert units.abs().max().max() <= 1
    price = data.prices.loc[period, trades.columns]
    assert not ((trades != 0) & price.isna()).any().any()
    pnl = (units.shift(1) * data.marks.diff().loc[period, trades.columns]).sum(axis=1)
    equity = 100000 + pnl.cumsum()
    r = pnl / equity.shift(1, fill_value=100000)
    metrics = (folder / "metrics.txt").read_text()
    assert f"${equity.iloc[-1]:,.2f}" in metrics
    assert f"{r.mean()/r.std()*np.sqrt(8760):.5f}" in metrics
    assert f"{(1-equity/equity.cummax()).max():.4%}" in metrics
    assert len(list(folder.glob("0*.png"))) >= 5
    for name in ("cumulative_return.png", "hist_return.png"):
        assert (folder / name).stat().st_size > 1000
    print("Passed CSV, exposure, execution, performance and figure checks.")


if __name__ == "__main__":
    verify()
