import pandas as pd
import numpy as np

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df["return"] = df["close"].pct_change()
    df["ma_fast"] = df["close"].rolling(10).mean()
    df["ma_slow"] = df["close"].rolling(30).mean()
    df["volatility"] = df["return"].rolling(20).std()
    df["range"] = df["high"] - df["low"]
    df.dropna(inplace=True)
    return df