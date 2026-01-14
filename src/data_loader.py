import yfinance as yf
import pandas as pd

def load_stock_data(ticker, start, end):

    #download historical price data
    df = yf.download(ticker, start=start, end=end)
    
    #remove rows with missing values
    df = df.dropna()

    #each row represents one trading day
    return df
