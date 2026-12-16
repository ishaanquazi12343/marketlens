"""Portfolio statistics and a long-only minimum-variance / max-Sharpe search (no external optimizer)."""
import numpy as np
import pandas as pd

from .metrics import TD, historical_cvar, historical_var, max_drawdown


def portfolio_returns(r, weights):
    w = pd.Series(weights, index=r.columns, dtype=float)
    w = w / w.sum()
    return r @ w


def portfolio_stats(r, weights, rf=0.0, ppy=TD):
    pr = portfolio_returns(r, weights)
    ann_ret = (1 + pr).prod() ** (ppy / len(pr)) - 1
    vol = pr.std(ddof=1) * np.sqrt(ppy)
    return {"Annual return": ann_ret, "Annual volatility": vol,
            "Sharpe": (ann_ret - rf) / vol, "Max drawdown": max_drawdown(pr),
            "VaR 95% (1 period)": historical_var(pr), "CVaR 95% (1 period)": historical_cvar(pr)}


def random_portfolios(r, n=3000, rf=0.0, seed=0, ppy=TD):
    """Random long-only weight vectors (Dirichlet). Returns a frame of weights and stats.

    NOTE: these are in-sample statistics on past data, not a forecast.
    """
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(r.shape[1]), n)
    mu, cov = r.mean().values * ppy, r.cov().values * ppy
    ret = w @ mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    df = pd.DataFrame(w, columns=r.columns)
    df["return"], df["vol"], df["sharpe"] = ret, vol, (ret - rf) / vol
    return df


def risk_contributions(r, weights, ppy=TD):
    """Share of portfolio variance contributed by each asset (sums to 1)."""
    w = pd.Series(weights, index=r.columns, dtype=float)
    w = w / w.sum()
    cov = r.cov() * ppy
    mrc = cov @ w
    return w * mrc / (w @ mrc)
