import pandas as pd
import yfinance as yf

# Get current S&P 500 constituents
url = (
    "https://raw.githubusercontent.com/datasets/"
    "s-and-p-500-companies/main/data/constituents.csv"
)

constituents = pd.read_csv(url)

tickers = constituents["Symbol"].str.replace(".", "-", regex=False).tolist()

# Download 10 years of adjusted daily prices
prices = yf.download(
    tickers, period="10y", interval="1d", auto_adjust=True, threads=True
)["Close"]

# Calculate daily returns
returns = prices.pct_change(fill_method=None)

# Save locally for future use
prices.to_parquet("data/sp500_prices.parquet")
returns.to_parquet("data/sp500_returns.parquet")
