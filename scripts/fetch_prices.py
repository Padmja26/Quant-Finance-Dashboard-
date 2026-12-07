import yfinance as yf, pandas as pd

tickers = ["ABCAPITAL","ACUTAAS","APOLLOHOSP","AXISCADES","BAJFINANCE","BHARTIARTL",
           "HINDALCO","JSL","PCBL","PRIVISCL","SAILIFE","SBIN","SHAILY",
           "SHYAMMETL","TVSMOTOR","ICICIBANK","UNIONBANK","ENTERO"]

px = yf.download([t + ".NS" for t in tickers] + ["^NSEI"],
                 start="2021-01-01", auto_adjust=True)["Close"]
px.columns = [c.replace(".NS", "") for c in px.columns]
px = px.rename(columns={"^NSEI": "NIFTY50"})
px.index.name = "Date"
px.dropna(how="all").to_csv("prices.csv")
print(px.shape, px.isna().mean().round(2).to_dict())