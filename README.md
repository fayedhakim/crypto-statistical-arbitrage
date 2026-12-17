# Cryptocurrency Statistical Arbitrage

Can a cryptocurrency's recent underperformance relative to the rest of the market predict a rebound? This Python project tests that question using rolling principal component analysis (PCA), an Ornstein–Uhlenbeck model and an hourly long/short backtest.

The first experiment exposed a sensitivity to position sizing. **Trading one unit per signal earned 5.69% before costs. Allocating 2.5% of equity per active token each hour lost 12.20% on the same signals.** The two approaches also used different amounts of capital, so the next experiment will match gross exposure.

![Cumulative gross return of the one-token strategy over the 2021–2022 test period](data/outputs/cumulative_return.png)

## Historical results

The baseline starts flat with $100,000 and trades a changing universe of up to 40 tokens. The test covers 8,760 hourly observations from September 26, 2021 through September 25, 2022 UTC.

| Position sizing | Gross return | Annualized Sharpe | Maximum drawdown |
|---|---:|---:|---:|
| One token per position | +5.69% | 0.387 | 18.59% |
| Fixed $2,500 at entry | −13.82% | −0.942 | 18.19% |
| 2.5% of equity per open position, rebalanced hourly | −12.20% | −1.079 | 15.20% |
| Equity split equally across open positions, rebalanced hourly | −36.91% | −1.268 | 42.73% |

The repository reproduces the first row with the original inputs. The remaining rows come from a separate replay of the same trade directions. Sharpe uses a zero benchmark and an annualization factor of $\sqrt{8760}$.

**Trading costs matter.** The baseline generated $5,692.57 in gross profit across 9,669 transactions. At a hypothetical five basis points per traded dollar, the $12.21 million of turnover would have cost about $6,106, leaving a loss of roughly $414 with orders held fixed.

## How the strategy works

1. **Select the universe.** At hour $t$, read the current top 40 and use the preceding 240 hours of returns. Require at least 80% valid historical prices before forward filling. Exclude incomplete or constant return series.
2. **Estimate market factors.** Standardize each token's returns and fit two principal components. Divide each loading by its token's hourly volatility to obtain factor weights. Applying these weights to the raw return matrix produces two factor histories.
3. **Measure relative performance.** Regress each token's hourly returns on both factors and an intercept. Accumulate the unexplained returns to obtain a path $X$ for each token.
4. **Estimate mean reversion.** Fit an AR(1) model to each path. For a fitted slope between zero and one, estimate the equilibrium mean and standard deviation, then calculate the distance from equilibrium in standard deviations.
5. **Trade and account for P&L.** Mark previous holdings to current prices before executing the new signals. The baseline trades individual tokens and can retain market exposure because it does not execute the factor hedges.

| Position | Open when flat | Close when held |
|---|---|---|
| Long | Score below −1.25 | Score above −0.50 |
| Short | Score above +1.25 | Score below +0.75 |

An invalid score or removal from the universe triggers an exit at the next available quote. A missing quote carries the previous valuation forward.

![BTC s-score and trading thresholds during the first 30 days](data/outputs/04_BTC_s_score.png)

A fitted mean-reverting slope alone cannot establish a durable trading opportunity. The regression intercept forces in-sample residuals to sum to zero, so the accumulated path ends near zero by construction. A useful follow-up is to freeze the factor weights and test whether deviations converge on new observations.

## Run locally

Use Python 3.11 or 3.12. The historical backtest runs offline after installation. It requires two local CSV files under `data/inputs/`. The public source package omits the course datasets.

| File | Required layout |
|---|---|
| `coin_all_prices_full.csv` | `startTime`, `time`, then one numeric price column per token |
| `coin_universe_150K_40.csv` | `startTime`, `time`, then 40 columns containing token symbols at each hour |

Use unique UTC hourly timestamps and matching ticker symbols. Include at least 241 hourly prices before the first test timestamp. The supplied configuration expects BTC and ETH prices for the comparison charts. Exact reproduction requires the original historical data.

From the repository root on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/main.py
python verify.py
```

Optional environment variables `INPUT_FOLDER` and `OUTPUT_FOLDER` override the default directories. No API credentials are required.

## Code and outputs

| Module | Responsibility |
|---|---|
| [Dataset](tools/process_data.py) | Load hourly prices, align timestamps and filter eligible tokens |
| [PortfolioScorer](tools/scorer.py) | Estimate PCA factors, residuals, AR(1) coefficients and scores |
| [Portfolio](tools/portfolio.py) | Generate orders, update positions and calculate equity |
| [Simulator](tools/simulator.py) | Run the hourly loop and export results |
| [Performance](tools/performance.py) | Calculate risk metrics and generate seven charts |
| [Verification](verify.py) | Check eigenvectors, reconstruct holdings and reconcile performance |

The simulation writes two eigenvector histories (`task1a_1.csv`, `task1a_2.csv`), signed transactions (`trading_signal.csv`), [metrics](data/outputs/metrics.txt) and [figures](data/outputs/) to `data/outputs/`. A trade of +1 buys one unit, −1 sells one unit and 0 leaves the position unchanged.

## Research roadmap

- Compare PCA residuals with Johansen cointegration on small baskets under matched exposure and turnover constraints.
- Test explicit factor hedges and measure how much market exposure remains.
- Build a forward paper-trading experiment using completed Kraken candles and time-stamped universe snapshots. Record executable spreads, fees, borrow costs and simulated fills.

The current implementation is a historical simulation. It assumes frictionless execution and access to short positions. It has no live exchange connection.

## Background

The original project was developed by Fayed Hakim and Aarohi Soodan for Georgia Tech's Systems Computation for Finance course. The model adapts Marco Avellaneda and Jeong-Hyun Lee's [Statistical Arbitrage in the U.S. Equities Market](https://math.nyu.edu/~avellane/AvellanedaLeeStatArb071008.pdf) to hourly cryptocurrency data.
