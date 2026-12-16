"""Standard descriptive risk/return statistics on simple returns. `ppy` = periods per year (252 for daily data, 12 for monthly)."""
import numpy as np
import pandas as pd

TD = 252


def returns(prices):
    return prices.pct_change().dropna()


def annualized_return(r, ppy=TD):
    """Compound annual growth rate implied by the return series."""
    return (1 + r).prod() ** (ppy / len(r)) - 1


def annualized_vol(r, ppy=TD):
    return r.std(ddof=1) * np.sqrt(ppy)


def sharpe(r, rf=0.0, ppy=TD):
    """Annualized Sharpe ratio using a constant annual risk-free rate rf."""
    ex = r - rf / ppy
    return ex.mean() / ex.std(ddof=1) * np.sqrt(ppy)


def max_drawdown(r):
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def historical_var(r, level=0.95):
    """One-period historical VaR as a positive loss fraction: the (1-level) quantile of returns, negated."""
    return -np.quantile(r, 1 - level)


def historical_cvar(r, level=0.95):
    """Average loss on days at or beyond the VaR threshold (expected shortfall)."""
    q = np.quantile(r, 1 - level)
    return -r[r <= q].mean()


def summary(prices, rf=0.0, ppy=TD):
    r = returns(prices)
    rows = {c: {"Annual return": annualized_return(r[c], ppy), "Annual volatility": annualized_vol(r[c], ppy),
                "Sharpe": sharpe(r[c], rf, ppy), "Max drawdown": max_drawdown(r[c]),
                "VaR 95% (1 period)": historical_var(r[c]), "CVaR 95% (1 period)": historical_cvar(r[c])}
            for c in r.columns}
    return pd.DataFrame(rows).T
