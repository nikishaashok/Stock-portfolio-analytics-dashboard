# My stock dashboard
# run with: streamlit run app.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Portfolio Dashboard", layout="centered")

DAYS = 252  # trading days in a year
GREEN = "#0B6E4F"
RED = "#C8553D"
COLOURS = ["#0B6E4F", "#C8553D", "#2E4057", "#D4A017", "#7A7A7A", "#8E6C8A"]

# make the charts match the app background and font
plt.rcParams["font.family"] = "serif"
plt.rcParams["figure.facecolor"] = "#FAF8F3"
plt.rcParams["axes.facecolor"] = "#FAF8F3"


# cache the download for an hour so it doesn't download again on every click
@st.cache_data(ttl=3600)
def get_prices(tickers, period):
    df = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    df.index = df.index.strftime('%Y-%m-%d')
    prices = df["Close"]
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(tickers[0])
    return prices


def new_chart(title):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_title(title, loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return fig, ax


def show_chart(fig, ax, dates):
    # only label every few dates or the x axis gets crowded
    step = max(len(dates) // 6, 1)
    ax.set_xticks(dates[::step])
    st.pyplot(fig)


# sidebar
st.sidebar.header("Settings")
typed = st.sidebar.text_input("Tickers (comma-separated)", "AAPL, MSFT, NVDA, JPM")
benchmark = st.sidebar.text_input("Benchmark", "SPY").strip().upper()
period = st.sidebar.selectbox("Period", ["6mo", "1y", "2y", "5y"], index=1)
rf = st.sidebar.number_input("Risk-free rate (%)", 0.0, 20.0, 3.0) / 100

tickers = []
for t in typed.split(","):
    t = t.strip().upper()
    if t != "" and t not in tickers:
        tickers.append(t)

if len(tickers) == 0:
    st.warning("Enter at least one ticker.")
    st.stop()

to_download = tickers.copy()
if benchmark not in to_download:
    to_download.append(benchmark)
prices = get_prices(to_download, period)

# drop any ticker that didn't download
good = []
for t in tickers:
    if t in prices.columns and prices[t].notna().sum() > 0:
        good.append(t)
    else:
        st.error(f"Couldn't get data for {t}, so I left it out.")
tickers = good

if len(tickers) == 0 or prices[benchmark].notna().sum() == 0:
    st.error("Not enough data to show anything. Try different tickers.")
    st.stop()

# keep only the columns that worked, then drop days with missing prices
keep = tickers.copy()
if benchmark not in keep:
    keep.append(benchmark)
prices = prices[keep].dropna()
returns = prices.pct_change().dropna()

st.title("Portfolio Dashboard")
st.caption(f"Prices from Yahoo Finance for the last {period}. Benchmark is {benchmark}.")

tab1, tab2, tab3 = st.tabs(["Stocks", "Correlation", "My portfolio"])


# tab 1: each stock vs the benchmark
with tab1:
    # growth of $100 for each stock
    fig, ax = new_chart("Growth of $100")
    i = 0
    for t in keep:
        growth = prices[t] / prices[t].iloc[0] * 100
        if t == benchmark:
            ax.plot(growth.index, growth, label=t, color="black", linestyle="--")
        else:
            ax.plot(growth.index, growth, label=t, color=COLOURS[i % len(COLOURS)])
            i = i + 1
    ax.legend(frameon=False)
    show_chart(fig, ax, prices.index)

    # table of numbers for each stock
    rows = []
    for t in keep:
        r = returns[t]
        total = prices[t].iloc[-1] / prices[t].iloc[0] - 1
        yearly = r.mean() * DAYS
        vol = r.std() * np.sqrt(DAYS)
        sharpe = (yearly - rf) / vol
        beta = r.cov(returns[benchmark]) / returns[benchmark].var()
        rows.append([t, round(total * 100, 1), round(yearly * 100, 1),
                     round(vol * 100, 1), round(sharpe, 2), round(beta, 2)])

    table = pd.DataFrame(rows, columns=["Ticker", "Total return %", "Yearly return %",
                                        "Volatility %", "Sharpe", "Beta"])
    st.dataframe(table, hide_index=True)
    st.caption("Yearly return and volatility are the daily numbers scaled up by 252 trading days.")


# tab 2: correlation
with tab2:
    if len(tickers) < 2:
        st.info("Add at least two tickers to see correlations.")
    else:
        corr = returns[tickers].corr()
        fig, ax = plt.subplots(figsize=(6, 5))
        img = ax.imshow(corr, cmap="BrBG", vmin=-1, vmax=1)
        ax.set_xticks(range(len(tickers)))
        ax.set_xticklabels(tickers)
        ax.set_yticks(range(len(tickers)))
        ax.set_yticklabels(tickers)
        for a in range(len(tickers)):
            for b in range(len(tickers)):
                ax.text(b, a, round(corr.iloc[a, b], 2), ha="center", va="center")
        fig.colorbar(img)
        ax.set_title("Correlation of daily returns", loc="left")
        st.pyplot(fig)
        st.caption("Stocks with lower correlation help more with diversification.")


# tab 3: build a portfolio
with tab3:
    st.write("Pick a weight for each stock. If they don't add up to 100 I scale them so they do.")

    weights = []
    cols = st.columns(len(tickers))
    for i in range(len(tickers)):
        w = cols[i].number_input(tickers[i] + " %", 0.0, 100.0, 100 / len(tickers))
        weights.append(w)

    weights = np.array(weights)
    if weights.sum() == 0:
        st.warning("At least one weight has to be more than 0.")
        st.stop()
    weights = weights / weights.sum()

    # daily portfolio return = weighted sum of the stock returns
    port = (returns[tickers] * weights).sum(axis=1)
    bench = returns[benchmark]

    port_value = (1 + port).cumprod() * 100
    bench_value = (1 + bench).cumprod() * 100

    port_yearly = port.mean() * DAYS
    port_vol = port.std() * np.sqrt(DAYS)
    bench_yearly = bench.mean() * DAYS
    bench_vol = bench.std() * np.sqrt(DAYS)

    c1, c2, c3 = st.columns(3)
    c1.metric("Yearly return", f"{round(port_yearly * 100, 1)}%",
              f"{round((port_yearly - bench_yearly) * 100, 1)}% vs {benchmark}")
    c2.metric("Volatility", f"{round(port_vol * 100, 1)}%",
              f"{round((port_vol - bench_vol) * 100, 1)}% vs {benchmark}", delta_color="inverse")
    c3.metric("Sharpe", round((port_yearly - rf) / port_vol, 2))

    fig, ax = new_chart("My portfolio vs " + benchmark + " (growth of $100)")
    ax.plot(port_value.index, port_value, label="My portfolio", color=GREEN)
    ax.plot(bench_value.index, bench_value, label=benchmark, color="black", linestyle="--")
    ax.legend(frameon=False)
    show_chart(fig, ax, port_value.index)

    # try a lot of random weights and keep the one with the best Sharpe
    st.subheader("Random portfolio search")
    st.write("This tries 1,000 random sets of weights and finds the one with the highest Sharpe ratio.")

    if st.button("Run it"):
        np.random.seed(1)
        all_returns = []
        all_vols = []
        best_sharpe = -999
        best_weights = None

        for k in range(1000):
            w = np.random.random(len(tickers))
            w = w / w.sum()
            p = (returns[tickers] * w).sum(axis=1)
            yearly = p.mean() * DAYS
            vol = p.std() * np.sqrt(DAYS)
            sharpe = (yearly - rf) / vol
            all_returns.append(yearly)
            all_vols.append(vol)
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_weights = w
                best_point = (vol, yearly)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(np.array(all_vols) * 100, np.array(all_returns) * 100, s=8, color="#9DB5A8")
        ax.scatter(best_point[0] * 100, best_point[1] * 100, s=120, color=RED, marker="x",
                   label="Best Sharpe")
        ax.set_xlabel("Volatility %")
        ax.set_ylabel("Yearly return %")
        ax.set_title("1,000 random portfolios", loc="left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False)
        st.pyplot(fig)

        best = pd.DataFrame({"Ticker": tickers, "Weight %": np.round(best_weights * 100, 1)})
        st.write(f"Best Sharpe ratio: {round(best_sharpe, 2)}")
        st.dataframe(best, hide_index=True)
        st.caption("This only looks at past prices, so it isn't a prediction or investment advice.")
