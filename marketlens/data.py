"""Price data. This project ships only SYNTHETIC sample prices (geometric Brownian motion).

You can load your own real prices with load_csv() (columns: date, then one column per ticker).
"""
import numpy as np
import pandas as pd

# Fictional assets with made-up annual drift / volatility. Not real securities.
SAMPLE_ASSETS = {
    "SYN-EQ": (0.08, 0.18),    # equity-like
    "SYN-TECH": (0.12, 0.30),  # higher growth, higher volatility
    "SYN-BOND": (0.03, 0.05),  # low volatility
    "SYN-GOLD": (0.04, 0.15),
}


def synthetic_prices(days=1260, seed=7, market_corr=0.5):
    """Daily prices for the fictional assets, correlated through a shared 'market' factor."""
    rng = np.random.default_rng(seed)
    market = rng.standard_normal(days)
    out = {}
    for name, (mu, sigma) in SAMPLE_ASSETS.items():
        idio = rng.standard_normal(days)
        z = np.sqrt(market_corr) * market + np.sqrt(1 - market_corr) * idio
        daily = (mu - 0.5 * sigma**2) / 252 + sigma / np.sqrt(252) * z
        out[name] = 100 * np.exp(np.cumsum(daily))
    idx = pd.bdate_range("2020-01-01", periods=days)
    return pd.DataFrame(out, index=idx)


def load_csv(path):
    df = pd.read_csv(path, parse_dates=[0], index_col=0).sort_index()
    return df.dropna(how="all").ffill()
