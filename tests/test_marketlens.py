import numpy as np
import pandas as pd

from marketlens import metrics, portfolio
from marketlens.data import synthetic_prices


def test_known_values():
    r = pd.Series([0.01, -0.02, 0.03, 0.0, -0.01])
    wealth = (1 + r).cumprod()
    assert np.isclose(metrics.max_drawdown(r), (wealth / wealth.cummax() - 1).min())
    assert np.isclose(metrics.max_drawdown(pd.Series([0.1, 0.1])), 0.0)
    # 1 day of -50% after a flat day gives drawdown -0.5
    assert np.isclose(metrics.max_drawdown(pd.Series([0.0, -0.5])), -0.5)


def test_var_cvar_ordering():
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 5000))
    assert metrics.historical_cvar(r) >= metrics.historical_var(r) > 0
    # for a normal(0, 1%), 95% VaR is about 1.645%
    assert abs(metrics.historical_var(r) - 0.01645) < 0.002


def test_constant_growth():
    r = pd.Series([0.001] * 252)
    assert np.isclose(metrics.annualized_return(r), 1.001**252 - 1)
    assert metrics.annualized_vol(r) < 1e-12


def test_portfolio_single_asset_equals_asset():
    p = synthetic_prices(days=300)
    r = metrics.returns(p)
    s = portfolio.portfolio_stats(r, {"SYN-EQ": 1, "SYN-TECH": 0, "SYN-BOND": 0, "SYN-GOLD": 0})
    assert np.isclose(s["Annual return"], metrics.annualized_return(r["SYN-EQ"]))


def test_risk_contributions_sum_to_one():
    r = metrics.returns(synthetic_prices(days=400))
    rc = portfolio.risk_contributions(r, [1, 1, 1, 1])
    assert np.isclose(rc.sum(), 1.0)


def test_synthetic_is_reproducible():
    assert synthetic_prices(seed=3).equals(synthetic_prices(seed=3))


def test_monthly_annualization():
    r = pd.Series([0.01] * 12)
    assert np.isclose(metrics.annualized_return(r, ppy=12), 1.01**12 - 1)
    r2 = pd.Series([0.01, -0.01] * 6)
    assert np.isclose(metrics.annualized_vol(r2, ppy=12), r2.std(ddof=1) * np.sqrt(12))


def test_real_series_transformations():
    from marketlens.real_data import gold_return, sp500_total_return, treasury_proxy_return

    sp = pd.DataFrame({"Date": ["2000-01-01", "2000-02-01"], "SP500": [100.0, 110.0], "Dividend": [12.0, 12.0]})
    assert np.isclose(sp500_total_return(sp).iloc[0], (110 + 1) / 100 - 1)       # 12/12 = 1 dividend per month
    g = pd.DataFrame({"Date": ["2000-01", "2000-02"], "Price": [300.0, 330.0]})
    assert np.isclose(gold_return(g).iloc[0], 0.10)
    y = pd.DataFrame({"Date": ["2000-01-01", "2000-02-01", "2000-03-01"], "Rate": [6.0, 6.0, 5.0]})
    t = treasury_proxy_return(y)
    assert np.isclose(t.iloc[0], 0.06 / 12)                                       # unchanged yield: just the coupon
    assert np.isclose(t.iloc[1], 0.06 / 12 + 7 * 0.01)                            # yield falls 1 point: price gain ~7%


def test_committed_real_table_loads():
    from marketlens.real_data import load_real_monthly_returns

    r = load_real_monthly_returns()
    assert r.shape[1] == 3 and len(r) > 500 and r.notna().all().all()
