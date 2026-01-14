import pandas as pd

def add_features(df):

    #moving average over 10 days
    df["SMA_10"] = df["Close"].rolling(10).mean()
    
    #moving average over 50 days
    df["SMA_50"] = df["Close"].rolling(50).mean()
    
    #daily return measures momentum
    df["Daily_Return"] = df["Close"].pct_change()

    #target variable is next day's closing price
    df["Target"] = df["Close"].shift(-1)

    #drop rows with NaN values created by rolling windows
    df = df.dropna()

    return df
