"""MarketLens: Streamlit app. Built-in data is SYNTHETIC; upload a CSV to use your own prices."""
import pandas as pd
import plotly.express as px
import streamlit as st

from marketlens import metrics, portfolio
from marketlens.data import load_csv, synthetic_prices

st.set_page_config(page_title="MarketLens", layout="wide")
st.title("MarketLens")
up = st.sidebar.file_uploader("Optional: CSV of prices (first column date, then one column per ticker)", type="csv")
if up is not None:
    prices = load_csv(up)
    st.info("Using your uploaded prices. Statistics describe the past only.")
else:
    prices = synthetic_prices()
    st.warning("Showing SYNTHETIC sample prices for fictional assets (SYN-*). They are not real market data.")

rf = st.sidebar.slider("Risk-free rate (annual)", 0.0, 0.08, 0.02, 0.005)
chosen = st.sidebar.multiselect("Assets", list(prices.columns), default=list(prices.columns))
if len(chosen) < 2:
    st.stop()
prices = prices[chosen]
r = metrics.returns(prices)

t1, t2, t3 = st.tabs(["Compare assets", "Portfolio", "Risk"])
with t1:
    st.plotly_chart(px.line(prices / prices.iloc[0] * 100, title="Growth of 100"), width="stretch")
    st.dataframe(metrics.summary(prices, rf).style.format("{:.3f}"), width="stretch")
    st.plotly_chart(px.imshow(r.corr(), text_auto=".2f", title="Correlation of daily returns", zmin=-1, zmax=1), width="stretch")
with t2:
    st.write("Set weights (normalized to sum to 1).")
    w = {c: st.number_input(c, 0.0, 1.0, 1.0 / len(chosen), 0.05, key=f"w{c}") for c in chosen}
    if sum(w.values()) == 0:
        st.stop()
    stats = portfolio.portfolio_stats(r, w, rf)
    st.dataframe(pd.Series(stats).to_frame("Portfolio").style.format("{:.3f}"))
    pr = portfolio.portfolio_returns(r, w)
    st.plotly_chart(px.line((1 + pr).cumprod() * 100, title="Portfolio growth of 100"), width="stretch")
    sims = portfolio.random_portfolios(r, rf=rf)
    fig = px.scatter(sims, x="vol", y="return", color="sharpe", title="3,000 random long-only portfolios (in-sample)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Past statistics on this sample only. This is not a forecast and not investment advice.")
with t3:
    rc = portfolio.risk_contributions(r, w)
    st.plotly_chart(px.bar(rc, title="Share of portfolio variance by asset"), width="stretch")
    st.write("VaR/CVaR here are historical: the loss exceeded on the worst 5% of past days, and the average loss on those days.")
