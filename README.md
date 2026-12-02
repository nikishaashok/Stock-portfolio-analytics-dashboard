# Portfolio Dashboard

A Streamlit app I made to compare stocks and try out portfolio weights. It gets prices from Yahoo Finance with yfinance.

Live version: https://nikisha-stock-dashboard.streamlit.app

## What it does

The first tab shows growth of $100 for each stock next to a benchmark (SPY by default), plus a table with total return, yearly return, volatility, Sharpe ratio and beta. The second tab is a correlation heatmap of daily returns.

In the last tab you pick a weight for each stock and it shows how that portfolio did against the benchmark. There's also a button that tries 1,000 random sets of weights and picks the one with the best Sharpe ratio.

## Running it

```
pip install -r requirements.txt
streamlit run app.py
```

Uses pandas, numpy, matplotlib and Streamlit.

This is a school project, not investment advice.
