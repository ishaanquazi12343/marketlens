"""Portfolio statistics and a long-only minimum-variance / max-Sharpe search (no external optimizer)."""
import numpy as np
import pandas as pd

from .metrics import TD, historical_cvar, historical_var, max_drawdown


def portfolio_returns(r, weights):
    w = pd.Series(weights, index=r.columns, dtype=float)
    w = w / w.sum()
    return r @ w


def portfolio_stats(r, weights, rf=0.0):
    pr = portfolio_returns(r, weights)
    ann_ret = (1 + pr).prod() ** (TD / len(pr)) - 1
    vol = pr.std(ddof=1) * np.sqrt(TD)
    return {"Annual return": ann_ret, "Annual volatility": vol,
            "Sharpe": (ann_ret - rf) / vol, "Max drawdown": max_drawdown(pr),
            "VaR 95% (1 day)": historical_var(pr), "CVaR 95% (1 day)": historical_cvar(pr)}


def random_portfolios(r, n=3000, rf=0.0, seed=0):
    """Random long-only weight vectors (Dirichlet). Returns a frame of weights and stats.

    NOTE: these are in-sample statistics on past data, not a forecast.
    """
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(r.shape[1]), n)
    mu, cov = r.mean().values * TD, r.cov().values * TD
    ret = w @ mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    df = pd.DataFrame(w, columns=r.columns)
    df["return"], df["vol"], df["sharpe"] = ret, vol, (ret - rf) / vol
    return df


def risk_contributions(r, weights):
    """Share of portfolio variance contributed by each asset (sums to 1)."""
    w = pd.Series(weights, index=r.columns, dtype=float)
    w = w / w.sum()
    cov = r.cov() * TD
    mrc = cov @ w
    return w * mrc / (w @ mrc)
