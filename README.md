# Stock & Portfolio Analytics Dashboard

An interactive web app for analyzing stocks and building portfolios, built with Python, Streamlit, and Plotly using live Yahoo Finance data.

## Features
- **Single Stock** – price chart with 50/200-day moving averages, drawdown chart, and key metrics (total return, CAGR, volatility, Sharpe ratio, max drawdown)
- **Compare** – growth of $100 across stocks vs a benchmark (default SPY), side-by-side stats table, and beta vs the benchmark
- **Correlation** – heatmap of daily return correlations to assess diversification
- **Portfolio Builder** – set custom weights and compare against the benchmark; Monte Carlo optimizer (5,000 random portfolios) plots the efficient frontier and suggests max-Sharpe weights

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tech
Python · pandas · NumPy · Plotly · Streamlit · yfinance

*For educational purposes only — not investment advice.*
