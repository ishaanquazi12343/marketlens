"""Real monthly market data from public datasets (github.com/datasets mirrors of Shiller, gold and Treasury series).

Series:
  SP500   Shiller's monthly S&P 500 price index and annualized dividends.
          Total return (approx.) = (price_t + dividend_t / 12) / price_{t-1} - 1.
          Shiller's monthly price is an average of daily closes within the month, so monthly returns are
          smoothed and understate true volatility. This is a known property of that series.
  GOLD    Monthly gold price in USD per ounce (market-determined from 1971; fixed before then, so we start in 1975).
  UST10Y  APPROXIMATION of 10-year Treasury total return from the monthly yield series:
          r_t = y_{t-1} / 12 - D * (y_t - y_{t-1}), with a constant modified duration D = 7.
          It ignores convexity and changing duration, so it is only a rough proxy, not a real bond index.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/datasets/"
SOURCES = {
    "sp500": BASE + "s-and-p-500/main/data/data.csv",
    "gold": BASE + "gold-prices/main/data/monthly.csv",
    "ust10y": BASE + "bond-yields-us-10y/main/data/monthly.csv",
}
ROOT = Path(__file__).resolve().parents[1] / "data"
RAW = ROOT / "raw"
DERIVED = ROOT / "real_monthly_returns.csv"
DURATION = 7.0


def _fetch(name):
    path = RAW / f"{name}.csv"
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCES[name], path)
    return pd.read_csv(path)


def month_end(s):
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp("M")


def sp500_total_return(raw):
    d = pd.DataFrame({"date": month_end(raw["Date"]), "price": raw["SP500"], "div": raw["Dividend"]}).dropna().set_index("date")
    return ((d["price"] + d["div"] / 12) / d["price"].shift(1) - 1).dropna().rename("S&P 500 (approx. total return)")


def gold_return(raw):
    d = pd.DataFrame({"date": month_end(raw["Date"]), "p": raw["Price"]}).set_index("date")["p"]
    return d.pct_change().dropna().rename("Gold (USD/oz)")


def treasury_proxy_return(raw, duration=DURATION):
    y = pd.Series(raw["Rate"].values / 100.0, index=month_end(raw["Date"]))
    r = y.shift(1) / 12 - duration * (y - y.shift(1))
    return r.dropna().rename("10Y Treasury (duration proxy)")


def build_real_monthly_returns(start="1975-01-31"):
    parts = [sp500_total_return(_fetch("sp500")), gold_return(_fetch("gold")), treasury_proxy_return(_fetch("ust10y"))]
    df = pd.concat(parts, axis=1).dropna()
    df = df[df.index >= start]
    df.to_csv(DERIVED)
    return df


def load_real_monthly_returns(refresh=False):
    """Monthly returns (not prices). Uses the committed derived table unless refresh=True."""
    if refresh or not DERIVED.exists():
        return build_real_monthly_returns()
    return pd.read_csv(DERIVED, index_col=0, parse_dates=True)


def returns_to_prices(r):
    return (1 + r).cumprod() * 100
