"""
Stock and portfolio dashboard.
Run with: streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Portfolio Dashboard", layout="wide")
TRADING_DAYS = 252

# My own chart colours instead of the Plotly defaults
COLOURS = ["#0B6E4F", "#C8553D", "#2E4057", "#D4A017", "#7A7A7A", "#8E6C8A"]
pio.templates["mine"] = go.layout.Template(pio.templates["simple_white"])
pio.templates["mine"].layout.update(
    colorway=COLOURS,
    font=dict(family="Georgia, serif", size=13, color="#1B1B1B"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=50, b=10),
    legend=dict(orientation="h", y=-0.15),
)
pio.templates.default = "mine"


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None)


@st.cache_data(ttl=3600)
def load_prices(tickers, period):
    df = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    df.index = df.index.strftime('%Y-%m-%d')
    prices = df["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    return prices.dropna(how="all")


def stats(series, rf):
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


# Sidebar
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
    st.error(f"Couldn't get data for {', '.join(missing)}. Check the ticker or try again later.")
    tickers = [t for t in tickers if t not in missing]
    if not tickers or benchmark in missing:
        st.stop()

returns = prices.pct_change().dropna(how="all")

st.title("Portfolio Dashboard")
st.caption(f"Prices from Yahoo Finance, last {period}, compared against {benchmark}.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Single stock", "Compare", "Correlation", "Portfolio builder"]
)

with tab1:
    pick = st.selectbox("Stock", tickers)
    s = prices[pick].dropna()
    st_ = stats(s, rf)

    cols = st.columns(5)
    cols[0].metric("Total return", f"{st_['Total Return']:.1%}")
    cols[1].metric("CAGR", f"{st_['Annual Return (CAGR)']:.1%}")
    cols[2].metric("Volatility", f"{st_['Annual Volatility']:.1%}")
    cols[3].metric("Sharpe", f"{st_['Sharpe Ratio']:.2f}")
    cols[4].metric("Max drawdown", f"{st_['Max Drawdown']:.1%}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s, name="Close"))
    fig.add_trace(go.Scatter(x=s.index, y=s.rolling(50).mean(), name="50-day avg"))
    fig.add_trace(go.Scatter(x=s.index, y=s.rolling(200).mean(), name="200-day avg"))
    fig.update_layout(title=f"{pick} price", height=450, xaxis_title=None)
    show(fig)

    dd = s / s.cummax() - 1
    fig_dd = px.area(x=dd.index, y=dd, title=f"{pick} drawdown",
                     color_discrete_sequence=[COLOURS[1]])
    fig_dd.update_layout(height=280, yaxis_tickformat=".0%", xaxis_title=None, yaxis_title=None)
    show(fig_dd)

with tab2:
    cmp = tickers + ([benchmark] if benchmark not in tickers else [])
    norm = prices[cmp].dropna() / prices[cmp].dropna().iloc[0] * 100
    fig = px.line(norm, title="Growth of $100")
    fig.update_layout(height=450, xaxis_title=None, yaxis_title="Value ($)", legend_title=None)
    show(fig)

    table = pd.DataFrame({t: stats(prices[t], rf) for t in cmp}).T
    st.dataframe(
        table.style.format({
            "Total Return": "{:.1%}", "Annual Return (CAGR)": "{:.1%}",
            "Annual Volatility": "{:.1%}", "Sharpe Ratio": "{:.2f}",
            "Max Drawdown": "{:.1%}",
        }),
        width="stretch",
    )

    # Beta against the benchmark
    betas = {}
    for t in tickers:
        pair = returns[[t, benchmark]].dropna()
        if t != benchmark and len(pair) > 1:
            betas[t] = pair[t].cov(pair[benchmark]) / pair[benchmark].var()
    if betas:
        st.subheader(f"Beta vs {benchmark}")
        st.bar_chart(pd.Series(betas, name="Beta"))

with tab3:
    if len(tickers) < 2:
        st.info("Add at least two tickers to see correlations.")
    else:
        corr = returns[tickers].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="BrBG",
                        zmin=-1, zmax=1, title="Correlation of daily returns")
        fig.update_layout(height=500)
        show(fig)
        st.caption("The lower the correlation between two holdings, the more they help with diversification.")

with tab4:
    st.write("Set a weight for each stock. They get rescaled so they add up to 100%.")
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
    labels = ["Total return", "CAGR", "Volatility", "Sharpe", "Max drawdown"]
    keys = ["Total Return", "Annual Return (CAGR)", "Annual Volatility", "Sharpe Ratio", "Max Drawdown"]
    fmts = ["{:.1%}", "{:.1%}", "{:.1%}", "{:.2f}", "{:.1%}"]
    for col, label, key, fmt in zip(cols, labels, keys, fmts):
        col.metric(label, fmt.format(ps[key]), delta=fmt.format(ps[key] - bs[key]) + f" vs {benchmark}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=port_val.index, y=port_val, name="My portfolio"))
    fig.add_trace(go.Scatter(x=bench_val.index, y=bench_val, name=benchmark))
    fig.update_layout(title="Portfolio vs benchmark (growth of $100)", height=450)
    show(fig)

    c1, c2 = st.columns(2)
    with c1:
        show(px.pie(values=weights, names=weights.index, title="Allocation", hole=0.5))

    # Try 5,000 random weightings and keep the one with the best Sharpe ratio
    with c2:
        st.subheader("Optimizer")
        if st.button("Find max-Sharpe weights"):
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
                             color_continuous_scale="Greens",
                             title="5,000 random portfolios")
            fig.add_trace(go.Scatter(x=[p_vol[p_sh.argmax()]],
                                     y=[p_ret[p_sh.argmax()]], mode="markers",
                                     marker=dict(size=14, color=COLOURS[1], symbol="x"),
                                     name="Best Sharpe"))
            fig.update_layout(xaxis_tickformat=".0%", yaxis_tickformat=".0%")
            show(fig)
            st.write("Suggested weights:")
            st.dataframe(pd.Series(best, index=tickers, name="Weight").map("{:.1%}".format))
            st.caption("Based on past prices only. Not a prediction and not investment advice.")
