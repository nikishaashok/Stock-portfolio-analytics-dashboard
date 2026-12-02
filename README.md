# Portfolio Dashboard

A Streamlit app I built to look at stock performance and try out portfolio weightings. Prices come from Yahoo Finance through yfinance.

Live version: https://nikisha-stock-dashboard.streamlit.app

## What it does

There are four tabs. The first shows one stock's price with its 50- and 200-day moving averages, a drawdown chart, and the usual numbers (total return, CAGR, volatility, Sharpe ratio, max drawdown). The second compares growth of $100 across your stocks and a benchmark, SPY by default, and works out each stock's beta. The third is a correlation heatmap of daily returns.

The last tab lets you set your own weights and see how that portfolio would have done against the benchmark. The optimizer button tries 5,000 random weightings and shows the one with the highest Sharpe ratio.

## Running it locally

```
pip install -r requirements.txt
streamlit run app.py
```

Built with pandas, NumPy, Plotly and Streamlit.

This is a school project, not investment advice.
