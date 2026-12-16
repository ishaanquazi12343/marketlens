# MarketLens

A small Streamlit app and Python library for comparing assets and measuring portfolio risk from daily price data.

> **Two datasets are built in, and the app labels which one is showing.** (1) *Real monthly data*, 1975 to 2026, built from public datasets (below). (2) *Synthetic daily data* for fictional assets (`SYN-*`) generated from random walks. You can also upload your own CSV of daily prices. Nothing here predicts returns.

## What it does

- **Compare assets:** growth of 100, annualized return and volatility, Sharpe ratio, maximum drawdown, historical VaR and CVaR (95%, 1 day), and a return-correlation heatmap.
- **Portfolio:** pick weights, get the same statistics for the portfolio, and see 3,000 random long-only portfolios plotted by volatility and return.
- **Risk:** each asset's share of portfolio variance.

All statistics are descriptive and in-sample: they describe the past data you give it. They are not forecasts or investment advice.

## Real data (default)

Monthly returns, January 1975 to September 2026 (621 months), built by `marketlens/real_data.py` from the public `datasets` mirrors on GitHub (original sources: Robert Shiller's U.S. stock market data; monthly gold prices; Federal Reserve 10-year Treasury yields; see those repositories for each source's terms). A small derived table is committed in `data/`; raw files are downloaded on demand.

| Series | How it is built | Caveat |
|---|---|---|
| S&P 500 | (price + dividend/12) / previous price - 1 | Shiller's monthly price is an average of the month's daily closes, so monthly returns are smoothed and volatility is understated |
| Gold (USD/oz) | month-over-month change in the monthly price | Free-market price only from 1971, hence the 1975 start |
| 10Y Treasury | **approximation**: yield/12 - 7 x change in yield (duration fixed at 7) | A rough proxy, not a bond index; ignores convexity and changing duration |

Statistics for the whole period (risk-free rate set to 0, monthly data, annualized with 12 periods per year):

| Series | Annual return | Annual volatility | Sharpe | Max drawdown | 1-month VaR 95% |
|---|---|---|---|---|---|
| S&P 500 (approx. total return) | 12.4% | 12.3% | 1.01 | -49.0% | 4.9% |
| Gold | 6.4% | 16.2% | 0.46 | -62.1% | 5.7% |
| 10Y Treasury (proxy) | 6.1% | 7.2% | 0.86 | -21.2% | 2.5% |

These describe one historical sample. Different start dates give different numbers (1975 to 2026 covers a long bond bull market), and none of it predicts the future.

## Definitions (simple returns; 252 periods per year for daily data, 12 for monthly)

- Annual return: compound growth rate implied by the series.
- Annual volatility: sample standard deviation of per-period returns × √(periods per year).
- Sharpe: mean excess per-period return / standard deviation × √(periods per year), using a constant risk-free rate you choose.
- Max drawdown: worst fall from a previous peak of cumulative wealth.
- VaR 95%: loss exceeded in the worst 5% of historical periods (days or months). CVaR: average loss in those periods.

## Install and run

```bash
git clone https://github.com/ishaanquazi12343/marketlens.git
cd marketlens
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
pytest
```

## Tests

`pytest` checks metrics against hand-computable cases (constant growth, a -50% day, normal-distribution VaR ≈ 1.645σ), that a one-asset portfolio equals the asset, that risk contributions sum to 1, and that the synthetic data is reproducible.

## Limitations

- Historical (not parametric or Monte Carlo) VaR; sensitive to the window used.
- Random-portfolio sampling rather than a true optimizer.
- No transaction costs, taxes or rebalancing; weights are fixed over the whole period.
- Uploaded CSVs are assumed to be daily; the real dataset is monthly only.
- The Treasury series is a duration-based proxy, and monthly S&P figures are smoothed (see table above).
