"""Backtest diagnostics and figures for the full project period."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as dates
from matplotlib.ticker import PercentFormatter

NAVY, TEAL, ORANGE, BLUE = "#173352", "#007e78", "#c75023", "#496ac5"


class Performance:
    def __init__(self, portfolio):
        self.p = portfolio
        self.s = portfolio.scorer
        self.folder = self.s.save_folder
        self.r = pd.Series(portfolio.hourly_returns).sort_index()
        self.nav = pd.Series(portfolio.portfolio_history).sort_index()
        self.drawdown = self.nav / self.nav.cummax().clip(lower=portfolio.initial_capital) - 1
        self.sharpe = np.sqrt(8760) * self.r.mean() / self.r.std() if self.r.std() else np.nan

    def save(self, fig, name):
        fig.savefig(self.folder / (name + ".png"), dpi=190, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def chart(title, ylabel, time=True):
        fig, ax = plt.subplots(figsize=(11, 4.7), layout="constrained")
        ax.set_title(title, loc="left", fontweight="bold", color=NAVY, pad=17, fontsize=16)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", color="#dce4ec")
        ax.set_axisbelow(True)
        ax.tick_params(colors=NAVY)
        ax.margins(x=.01)
        if time:
            locator = dates.AutoDateLocator(minticks=5, maxticks=10)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(dates.ConciseDateFormatter(locator))
            ax.set_xlabel("Date (UTC)")
        return fig, ax

    def benchmarks(self):
        # Apply the weights estimated through t-1 to the return ending at t.
        returns = self.s.returns.loc[self.r.index]
        curves = {}
        for j in range(2):
            weights = pd.DataFrame({t: w.iloc[j] for t, w in self.s.weights.items()}).T
            raw = (weights * returns[weights.columns]).sum(axis=1, min_count=1)
            curves[f"Eigenportfolio {j+1}"] = raw / weights.abs().sum(axis=1)
        for token in ("BTC", "ETH"):
            curves[token] = returns[token]
        frame = pd.DataFrame(curves)
        self.benchmark_returns = frame
        if frame.isna().any().any():
            raise ValueError("Missing benchmark returns")
        fig, ax = self.chart("Eigenportfolios, BTC and ETH", "Cumulative return")
        for (name, series), color in zip(frame.items(), [TEAL, NAVY, ORANGE, BLUE]):
            wealth = (1 + series).cumprod() - 1
            ax.plot(wealth.index, wealth, lw=1.25, color=color, label=name)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(ncol=4, frameon=False, loc="upper center")
        ax.margins(y=.18)
        self.save(fig, "01_cumulative_comparison")

    def snapshots(self):
        for n, stamp in enumerate(["2021-09-26 12:00", "2022-04-15 20:00"], 2):
            t = pd.Timestamp(stamp, tz="UTC")
            if t not in self.s.weights:
                continue
            fig, axes = plt.subplots(2, 1, figsize=(13, 8), layout="constrained")
            fig.suptitle(f"Eigenportfolio weights   /   {stamp} UTC", color=NAVY, weight="bold", fontsize=17)
            for j, ax in enumerate(axes):
                w = self.s.weights[t].iloc[j].sort_values(ascending=False)
                ax.bar(w.index, w, color=np.where(w >= 0, TEAL, ORANGE))
                ax.axhline(0, color=NAVY, lw=.8)
                ax.set_xlabel("Token, ranked by weight")
                ax.set_ylabel(f"Portfolio {j+1}   /   raw Q")
                ax.tick_params(axis="x", labelrotation=65, labelsize=8)
                ax.margins(x=.01)
                ax.spines[["top", "right"]].set_visible(False)
            self.save(fig, f"0{n}_weights_{t:%Y%m%d_%H%M}")

    def benchmark_score(self, token, t):
        """Estimate a chart-only score without changing the trading universe."""
        q = self.s.weights[t]
        window = self.s.returns.loc[t-pd.Timedelta(hours=self.s.M):t-pd.Timedelta(hours=1)]
        factors = window[q.columns].to_numpy() @ q.to_numpy().T
        y = window[token].to_numpy()
        if not np.isfinite(y).all():
            return np.nan
        design = np.column_stack([np.ones(len(y)), factors])
        residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        path = residual.cumsum()
        lag = np.column_stack([np.ones(len(y)-1), path[:-1]])
        a, b = np.linalg.lstsq(lag, path[1:], rcond=None)[0]
        if not 0 < b < 1:
            return np.nan
        equilibrium_sd = (path[1:] - lag @ [a, b]).std(ddof=1) / np.sqrt(1-b*b)
        return -a / (1-b) / equilibrium_sd if equilibrium_sd > 0 else np.nan

    def scores(self):
        scores = pd.DataFrame(self.s.scores).T.loc["2021-09-26":"2021-10-25"]
        for n, token in enumerate(["BTC", "ETH"], 4):
            if scores.empty:
                continue
            scores[token] = [self.benchmark_score(token, t) for t in scores.index]
            print(token, "usable scores", scores[token].count(), "/", len(scores))
            fig, ax = self.chart(f"{token}   /   Distance from equilibrium", "S-score")
            ax.plot(scores.index, scores[token], lw=1.1, color=NAVY)
            for y, label, color in [(-self.p.s_bo, "Open long", TEAL),
                                    (self.p.s_so, "Open short", ORANGE),
                                    (-self.p.s_sc, "Close long", BLUE),
                                    (self.p.s_bc, "Close short", "#905598")]:
                ax.axhline(y, ls="--", lw=1.2, color=color, label=f"{label} ({y:+.2f})")
            ax.legend(loc="upper center", ncol=4, frameon=False, fontsize=9)
            ax.margins(y=.17)
            self.save(fig, f"0{n}_{token}_s_score")
        self.chart_scores = scores

    def generate(self):
        self.folder.mkdir(exist_ok=True, parents=True)
        self.benchmarks()
        self.snapshots()
        self.scores()
        cumulative = self.nav / self.p.initial_capital - 1
        fig, ax = self.chart("Statistical arbitrage strategy", "Cumulative return")
        ax.plot(self.nav.index, cumulative, color=TEAL, lw=1.3)
        ax.axhline(0, color=NAVY, lw=.8)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        self.save(fig, "cumulative_return")
        fig, ax = self.chart("Distribution of hourly strategy returns", "Hours", False)
        ax.hist(self.r, bins=100, color=BLUE, log=True, rwidth=.93)
        ax.set_ylabel("Hours (log scale)")
        ax.set_xlabel("Hourly return")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        self.save(fig, "hist_return")
        summary = (
            f"Hours: {len(self.r)}\nInitial equity: ${self.p.initial_capital:,.2f}\n"
            f"Final equity: ${self.nav.iloc[-1]:,.2f}\nTotal return: {cumulative.iloc[-1]:.4%}\n"
            f"Annualized Sharpe (0% benchmark): {self.sharpe:.5f}\n"
            f"Maximum drawdown: {-self.drawdown.min():.4%}\nTrough: {self.drawdown.idxmin()}\n"
            f"Transactions: {int(pd.DataFrame(self.p.signal_history).abs().sum().sum())}\n"
        )
        (self.folder / "metrics.txt").write_text(summary)
        print(summary)
