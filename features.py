import pandas as pd
import numpy as np


def build_features(df: pd.DataFrame) -> pd.DataFrame:

    # --------------------------------------------------
    # FEATURES BASE
    # --------------------------------------------------
    df["return"]     = df["close"].pct_change()
    df["ma_fast"]    = df["close"].rolling(10).mean()
    df["ma_slow"]    = df["close"].rolling(30).mean()
    df["volatility"] = df["return"].rolling(20).std()
    df["range"]      = df["high"] - df["low"]

    # --------------------------------------------------
    # RSI (14)
    # --------------------------------------------------
    delta = df["close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = -delta.clip(upper=0).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss))

    # --------------------------------------------------
    # MACD (12/26/9)
    # --------------------------------------------------
    ema12           = df["close"].ewm(span=12, adjust=False).mean()
    ema26           = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"]      = ema12 - ema26
    df["macd_sig"]  = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_sig"]

    # --------------------------------------------------
    # BOLLINGER BANDS — posizione normalizzata [0, 1]
    # --------------------------------------------------
    ma20          = df["close"].rolling(20).mean()
    std20         = df["close"].rolling(20).std()
    upper         = ma20 + 2 * std20
    lower         = ma20 - 2 * std20
    band_width    = upper - lower
    df["bb_pos"]  = (df["close"] - lower) / band_width.replace(0, np.nan)
    df["bb_width"] = band_width / ma20   # volatilità relativa delle bande

    # --------------------------------------------------
    # ADX (14) — forza del trend
    # --------------------------------------------------
    high  = df["high"]
    low   = df["low"]
    close = df["close"]

    plus_dm  = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    # se +DM < -DM → azzera +DM e viceversa
    plus_dm  = plus_dm.where(plus_dm > minus_dm, 0.0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)

    atr14      = tr.ewm(span=14, adjust=False).mean()
    plus_di    = 100 * plus_dm.ewm(span=14, adjust=False).mean()  / atr14
    minus_di   = 100 * minus_dm.ewm(span=14, adjust=False).mean() / atr14
    dx         = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    df["adx"]  = dx.ewm(span=14, adjust=False).mean()

    # --------------------------------------------------
    # REGIME — trending / ranging (usato in ai_trader.py)
    # --------------------------------------------------
    df["regime"] = np.where(df["adx"] > 25, 1, 0)   # 1 = trending, 0 = ranging

    # --------------------------------------------------
    # PULIZIA
    # --------------------------------------------------
    df.dropna(inplace=True)
    return df


# Lista features usata sia in training che in prediction
FEATURE_COLS = [
    "return", "ma_fast", "ma_slow", "volatility", "range",
    "rsi", "macd", "macd_sig", "macd_hist",
    "bb_pos", "bb_width", "adx"
]
