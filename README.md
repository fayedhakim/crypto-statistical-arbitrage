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

The original `tools/` implementation is a historical simulation. The new
`cryptoarbstrat/` package adds a public Coinbase data pipeline and persistent
paper-trading path without changing that reproducibility baseline.

## Live-data research and paper trading

The extended implementation has four deliberately separate layers:

| Layer | Modules | Responsibility |
|---|---|---|
| Market data | `coinbase.py`, `collector.py`, `live.py` | Historical pagination, incremental recovery, REST quotes and reconnecting WebSocket quotes |
| Storage | `storage.py` | Deduplicated OHLCV, quotes, model runs, paper trades, positions and equity in SQLite |
| Research model | `model.py`, `signals.py` | Rolling PCA factors, residual AR(1)/OU estimates, half-life filtering and stateful score thresholds |
| Paper execution | `paper.py`, `service.py` | Fixed-dollar fractional positions executed at observed bid/ask with fees and optional slippage |

Only public market-data endpoints are used. No Coinbase account, API key or
trading permission is needed, and the code contains no order-submission path.

Install the dependencies and inspect the CLI:

```bash
python -m pip install -r requirements.txt
python -m cryptoarbstrat --help
```

Backfill enough completed hourly candles for an initial model fit:

```bash
python -m cryptoarbstrat backfill BTC-USD ETH-USD SOL-USD XRP-USD ADA-USD \
  --start 2025-01-01 --granularity 3600
```

Score the locally stored data without trading:

```bash
python -m cryptoarbstrat score BTC-USD ETH-USD SOL-USD XRP-USD ADA-USD
```

Run one data-update/model/paper-execution cycle. Repeating it before a new
completed candle only marks the existing portfolio and does not trade twice:

```bash
python -m cryptoarbstrat paper-step BTC-USD ETH-USD SOL-USD XRP-USD ADA-USD \
  --position-notional 2500 --fee-bps 5
```

For a prospective experiment, schedule `paper-step` shortly after each hourly
candle closes. It recovers missing completed candles before scoring. The live
ticker recorder is optional:

```bash
python -m cryptoarbstrat stream-quotes BTC-USD ETH-USD SOL-USD
python -m cryptoarbstrat status
```

The default database is `data/market/coinbase.sqlite3`, which is ignored by
Git. Use `--db PATH` before the subcommand to select another database. Dynamic
PCA is available with `--variance-threshold 0.75`; omitting it uses the original
two-component model. The default 48-candle half-life ceiling implements the
filter proposed in the Sigma discussion.

Run the offline implementation tests with:

```bash
python -m unittest discover -s tests -v
```

## Historical collection and dated research universes

The historical collector uses public [Binance spot OHLCV archives](https://github.com/binance/binance-public-data/) and discovers candidate markets from the archive catalog, including archived symbols that have since stopped trading. Each period starts at midnight UTC, anchored to the requested start date. The default ranks USDT markets every seven days by the sum of the prior 30 completed days of exchange quote volume. A market needs positive volume on at least 80% of those days, including the day before selection. A built-in list filters common stablecoin base assets.

```bash
python -m cryptoarbstrat history collect --run jan-2025 \
  --start 2025-01-01 --end 2025-02-01

python -m cryptoarbstrat history universe --run jan-2025 \
  --at 2025-01-08T00:00Z --basket-size 2
```

The start is inclusive and the end is exclusive. The first command stores each period's ranked top 40 and collects hourly OHLCV for those members plus 241 hours of pre-period warm-up. It reports periods with fewer than 40 eligible markets and memberships with missing hourly bars. Use `--symbols BTCUSDT ETHUSDT SOLUSDT XRPUSDT ADAUSDT` to limit a trial to five candidates. The default scans the archived quote universe and can take longer on the first run. Use `--quote`, `--rebalance-days`, and `--volume-days` to change the universe definition.

The second command reads the active universe at the requested timestamp. Use `--basket-size 3` for triples or omit the flag for membership and coverage only. A pair or triple is ranked by mean pairwise correlation of hourly returns using completed candles from the prior 240 hours. Assets with incomplete windows are skipped. This is a screening statistic for subsequent cointegration or mean-reversion tests.

The default research database is `data/market/binance_history.sqlite3`. It contains `history_periods`, `history_members`, and hourly `candles`. ZIPs are cached in `data/market/binance_cache/`. Rerun the same command to reuse the cache and update coverage as archives become available. Research prices are Binance spot USDT and Coinbase paper execution uses Coinbase quotes.

[CoinStats](https://coinstats.app/api-docs/api-docs/openapi/get-coins-charts) provides global-average price series for a cross-market comparison. [CoinMarketCap historical listings](https://coinmarketcap.com/api/documentation/pro-api-reference/cryptocurrency) are a paid-plan option for end-of-day market-cap ranks. [Kraken bulk OHLCVT](https://support.kraken.com/articles/360047124832-downloadable-historical-ohlcvt-open-high-low-close-volume-trades-data) is an alternative for exchange-specific hourly research.

## Scheduled live paper trading

`paper-live` updates the latest completed Coinbase candles, removes candles older than 30 days and quotes older than two days, and runs the hourly PCA/OU strategy. It keeps positions, fills, scores and equity history. The defaults use five Coinbase USD products and a dedicated `data/market/coinbase_live.sqlite3` database. You can change the products or pass `--retention-days` and `--quote-retention-days`.

```bash
python -m cryptoarbstrat paper-live BTC-USD ETH-USD SOL-USD XRP-USD ADA-USD
```

The [Cloudflare Worker](deploy/cloudflare) dispatches the GitHub Actions job at minute 17 of every UTC hour. The job runs on GitHub's hosted runner and writes results under **Actions → Coinbase paper trading**. Optionally set the repository variable `PAPER_PRODUCTS` to a space-separated list of Coinbase USD pairs. The run summary shows equity, cash, exposure and fills. The `coinbase-paper-results` artifact contains the trade ledger, equity curve, positions and scores.

### Move the paper account from the Mac

Do this when ready to cut over. Finish any running Mac job and stop its LaunchAgent before exporting, so only one runner writes the account. The export uses SQLite's backup API and keeps all paper-account history, including processed bars. It drops cached market data from the exported copy. The first GitHub trading run repopulates those candles.

```bash
launchctl bootout "gui/$(id -u)/com.fayedhakim.cryptoarbstrat.paper"
set -o pipefail
python3 scripts/paper_checkpoint.py export \
  "$HOME/Library/Application Support/CryptoStatArb/state/coinbase_live.sqlite3" |
  gh secret set PAPER_CHECKPOINT_B64 --repo fayedhakim/crypto-statistical-arbitrage
gh workflow enable paper-trading.yml --repo fayedhakim/crypto-statistical-arbitrage
gh workflow run paper-trading.yml --ref main -f import_mac_checkpoint=true \
  --repo fayedhakim/crypto-statistical-arbitrage
```

Use the authenticated GitHub CLI from the repo root. Confirm the import run succeeded and published `coinbase-paper-state-v2`, then remove the one-time secret with `gh secret delete PAPER_CHECKPOINT_B64 --repo fayedhakim/crypto-statistical-arbitrage`. The import places no fills and refuses to replace a current hosted checkpoint. Ordinary runs require the version 2 checkpoint and stop if it is missing or expired. Checkpoints and result artifacts are retained for 14 days, so preserve an account backup before a long pause. If moving back to the Mac after cloud trading has started, restore the latest hosted checkpoint before starting the LaunchAgent again.

### Deploy the Cloudflare Worker

Create a fine-grained GitHub personal access token restricted to `fayedhakim/crypto-statistical-arbitrage` with repository **Actions: Read and write**. Store it only as the Worker secret `GITHUB_DISPATCH_TOKEN`. From the repository root, run the following with Node.js and a Cloudflare account.

```bash
cd deploy/cloudflare
npx wrangler@4 login
npx wrangler@4 deploy
npx wrangler@4 secret put GITHUB_DISPATCH_TOKEN
```

Paste the token only at Wrangler's secret prompt. The Worker has no public HTTP route. After the next `:17` UTC trigger, look for the dispatch in the Worker logs and confirm GitHub posted paper results with the same Cloudflare scheduled timestamp. Cloudflare's acceptance log confirms dispatch only. GitHub's run summary confirms whether the strategy completed. Delayed executions use the latest completed bar and do not simulate fills at missed decision times.

## Replay a strategy on historical data

Run `history collect` for the desired dates before starting a replay. You can run several strategies over the same collected universe and candles.

```bash
python -m cryptoarbstrat backtest --run jan-2025 \
  --start 2025-01-08 --end 2025-01-15 --strategy pca-ou \
  --output-dir data/market/backtests/jan-pca-ou
```

For a new strategy, pass `--strategy module:function`. Its function receives a UTC-indexed close-price window ending before the decision bar and a Series of current position directions for the active universe. Return a Series indexed by symbols with directions −1, 0 or +1. The replay uses that bar's open for fills with configurable costs and marks equity at the close. Missing opens defer fills, and missing marks are counted in the equity output. The interval is UTC and end-exclusive. Each replay writes equity and trade CSVs to a fresh output folder.

## Background

The model adapts Marco Avellaneda and Jeong-Hyun Lee's [Statistical Arbitrage in the U.S. Equities Market](https://math.nyu.edu/~avellane/AvellanedaLeeStatArb071008.pdf) to hourly cryptocurrency data.
