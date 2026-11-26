"""
Stock & Portfolio Analytics Dashboard
Run with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Dashboard", layout="wide")
TRADING_DAYS = 252


# ---------------------------------------------------------------- data
@st.cache_data(ttl=3600)
def load_prices(tickers, period):
    df = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    df.index = df.index.strftime('%Y-%m-%d')
    prices = df["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    return prices.dropna(how="all")


def stats(series, rf):
    """Key performance stats for one price series."""
    s = series.dropna()
    r = s.pct_change().dropna()
    years = len(r) / TRADING_DAYS
    total = s.iloc[-1] / s.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = (r.mean() * TRADING_DAYS - rf) / vol if vol > 0 else np.nan
    drawdown = s / s.cummax() - 1
    return {
        "Total Return": total,
        "Annual Return (CAGR)": cagr,
        "Annual Volatility": vol,
        "Sharpe Ratio": sharpe,
        "Max Drawdown": drawdown.min(),
    }


# ---------------------------------------------------------------- sidebar
st.sidebar.header("Settings")
raw = st.sidebar.text_input("Tickers (comma-separated)", "AAPL, MSFT, NVDA, JPM")
tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
benchmark = st.sidebar.text_input("Benchmark", "SPY").strip().upper()
period = st.sidebar.selectbox("Period", ["6mo", "1y", "2y", "5y", "10y"], index=2)
rf = st.sidebar.number_input("Risk-free rate (annual %)", 0.0, 20.0, 3.0, 0.25) / 100

if not tickers:
    st.warning("Enter at least one ticker.")
    st.stop()

all_tickers = list(dict.fromkeys(tickers + [benchmark]))
with st.spinner("Downloading prices..."):
    prices = load_prices(all_tickers, period)

missing = [t for t in all_tickers if t not in prices.columns or prices[t].dropna().empty]
if missing:
    st.error(f"No data for: {', '.join(missing)}")
    tickers = [t for t in tickers if t not in missing]
    if not tickers or benchmark in missing:
        st.stop()

returns = prices.pct_change().dropna(how="all")

st.title("📈 Stock & Portfolio Analytics Dashboard")
st.caption(f"Data: Yahoo Finance · Period: {period} · Benchmark: {benchmark}")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Single Stock", "Compare", "Correlation", "Portfolio Builder"]
)

# ---------------------------------------------------------------- tab 1
with tab1:
    pick = st.selectbox("Stock", tickers)
    s = prices[pick].dropna()
    st_ = stats(s, rf)

    cols = st.columns(5)
    cols[0].metric("Total Return", f"{st_['Total Return']:.1%}")
    cols[1].metric("CAGR", f"{st_['Annual Return (CAGR)']:.1%}")
    cols[2].metric("Volatility", f"{st_['Annual Volatility']:.1%}")
    cols[3].metric("Sharpe", f"{st_['Sharpe Ratio']:.2f}")
    cols[4].metric("Max Drawdown", f"{st_['Max Drawdown']:.1%}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s, name="Close"))
    fig.add_trace(go.Scatter(x=s.index, y=s.rolling(50).mean(), name="50-day MA"))
    fig.add_trace(go.Scatter(x=s.index, y=s.rolling(200).mean(), name="200-day MA"))
    fig.update_layout(title=f"{pick} Price", height=450, xaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

    dd = s / s.cummax() - 1
    fig_dd = px.area(x=dd.index, y=dd, title=f"{pick} Drawdown")
    fig_dd.update_layout(height=280, yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None)
    st.plotly_chart(fig_dd, use_container_width=True)

# ---------------------------------------------------------------- tab 2
with tab2:
    cmp = tickers + ([benchmark] if benchmark not in tickers else [])
    norm = prices[cmp].dropna() / prices[cmp].dropna().iloc[0] * 100
    fig = px.line(norm, title="Growth of $100")
    fig.update_layout(height=450, xaxis_title=None, yaxis_title="Value ($)")
    st.plotly_chart(fig, use_container_width=True)

    table = pd.DataFrame({t: stats(prices[t], rf) for t in cmp}).T
    st.dataframe(
        table.style.format({
            "Total Return": "{:.1%}", "Annual Return (CAGR)": "{:.1%}",
            "Annual Volatility": "{:.1%}", "Sharpe Ratio": "{:.2f}",
            "Max Drawdown": "{:.1%}",
        }),
        use_container_width=True,
    )

    # Beta vs benchmark
    betas = {}
    for t in tickers:
        pair = returns[[t, benchmark]].dropna()
        if t != benchmark and len(pair) > 1:
            betas[t] = pair[t].cov(pair[benchmark]) / pair[benchmark].var()
    if betas:
        st.subheader(f"Beta vs {benchmark}")
        st.bar_chart(pd.Series(betas, name="Beta"))

# ---------------------------------------------------------------- tab 3
with tab3:
    if len(tickers) < 2:
        st.info("Add at least two tickers to see correlations.")
    else:
        corr = returns[tickers].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                        zmin=-1, zmax=1, title="Daily Return Correlation")
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Lower correlation between holdings = better diversification.")

# ---------------------------------------------------------------- tab 4
with tab4:
    st.write("Set weights for each stock (they're rescaled to add up to 100%).")
    wcols = st.columns(min(len(tickers), 6))
    raw_w = {}
    for i, t in enumerate(tickers):
        raw_w[t] = wcols[i % len(wcols)].number_input(
            f"{t} %", 0.0, 100.0, round(100 / len(tickers), 1), 1.0, key=f"w_{t}"
        )
    total_w = sum(raw_w.values())
    if total_w == 0:
        st.warning("Weights can't all be zero.")
        st.stop()
    weights = pd.Series(raw_w) / total_w

    rets = returns[tickers].dropna()
    port_ret = (rets * weights).sum(axis=1)
    port_val = (1 + port_ret).cumprod() * 100
    bench_val = (1 + returns[benchmark].loc[port_ret.index].fillna(0)).cumprod() * 100

    ps = stats(port_val, rf)
    bs = stats(bench_val, rf)
    cols = st.columns(5)
    for col, key, fmt in zip(
        cols,
        ["Total Return", "Annual Return (CAGR)", "Annual Volatility", "Sharpe Ratio", "Max Drawdown"],
        ["{:.1%}", "{:.1%}", "{:.1%}", "{:.2f}", "{:.1%}"],
    ):
        col.metric(key, fmt.format(ps[key]), delta=fmt.format(ps[key] - bs[key]) + f" vs {benchmark}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=port_val.index, y=port_val, name="Your Portfolio"))
    fig.add_trace(go.Scatter(x=bench_val.index, y=bench_val, name=benchmark))
    fig.update_layout(title="Portfolio vs Benchmark (Growth of $100)", height=450)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    c1.plotly_chart(px.pie(values=weights, names=weights.index, title="Allocation"),
                    use_container_width=True)

    # Max-Sharpe suggestion via random portfolios
    with c2:
        st.subheader("Optimizer")
        if st.button("Find max-Sharpe weights (5,000 random portfolios)"):
            rng = np.random.default_rng(42)
            mu = rets.mean() * TRADING_DAYS
            cov = rets.cov() * TRADING_DAYS
            W = rng.dirichlet(np.ones(len(tickers)), 5000)
            p_ret = W @ mu.values
            p_vol = np.sqrt(np.einsum("ij,jk,ik->i", W, cov.values, W))
            p_sh = (p_ret - rf) / p_vol
            best = W[p_sh.argmax()]
            frontier = pd.DataFrame({"Volatility": p_vol, "Return": p_ret, "Sharpe": p_sh})
            fig = px.scatter(frontier, x="Volatility", y="Return", color="Sharpe",
                             title="Random Portfolios (Efficient Frontier)")
            fig.add_trace(go.Scatter(x=[p_vol[p_sh.argmax()]],
                                     y=[p_ret[p_sh.argmax()]], mode="markers",
                                     marker=dict(size=14, color="red", symbol="star"),
                                     name="Max Sharpe"))
            fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)
            st.write("**Suggested weights:**")
            st.dataframe(pd.Series(best, index=tickers, name="Weight").map("{:.1%}".format))
            st.caption("Based on past data only — not a prediction or investment advice.")
