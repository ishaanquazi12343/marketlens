# MarketLens

A small Streamlit app and Python library for comparing assets and measuring portfolio risk from daily price data.

> **The built-in data is synthetic.** The four assets (`SYN-EQ`, `SYN-TECH`, `SYN-BOND`, `SYN-GOLD`) are fictional, generated from random walks with made-up drift and volatility. No real market data is bundled, and nothing here predicts returns. You can upload your own CSV of real prices (first column date, then one column per ticker) to analyze them.

## What it does

- **Compare assets:** growth of 100, annualized return and volatility, Sharpe ratio, maximum drawdown, historical VaR and CVaR (95%, 1 day), and a return-correlation heatmap.
- **Portfolio:** pick weights, get the same statistics for the portfolio, and see 3,000 random long-only portfolios plotted by volatility and return.
- **Risk:** each asset's share of portfolio variance.

All statistics are descriptive and in-sample: they describe the past data you give it. They are not forecasts or investment advice.

## Definitions (daily simple returns, 252 trading days per year)

- Annual return: compound growth rate implied by the series.
- Annual volatility: sample standard deviation of daily returns × √252.
- Sharpe: mean excess daily return / standard deviation × √252, using a constant risk-free rate you choose.
- Max drawdown: worst fall from a previous peak of cumulative wealth.
- VaR 95%: loss exceeded on the worst 5% of historical days. CVaR: average loss on those days.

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
- Data download is not built in; upload a CSV.
