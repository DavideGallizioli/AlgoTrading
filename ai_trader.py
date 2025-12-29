import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

from config import *
from features import build_features

MODEL_FILE = "model.joblib"
LAST_TRAIN_FILE = "last_train.txt"

# --------------------------------------------------
# MT5 INIT
# --------------------------------------------------
if not mt5.initialize():
    raise RuntimeError("MT5 non inizializzato")

# --------------------------------------------------
# DATA
# --------------------------------------------------
tf_map = {"H1": mt5.TIMEFRAME_H1}
rates = mt5.copy_rates_from_pos(SYMBOL, tf_map[TIMEFRAME], 0, 2000)

df = pd.DataFrame(rates)
df["time"] = pd.to_datetime(df["time"], unit="s")

cutoff = datetime.now() - timedelta(days=WINDOW_DAYS)
df = df[df["time"] >= cutoff]

df = build_features(df)
df["target"] = np.where(df["close"].shift(-1) > df["close"], 1, -1)

features = ["return", "ma_fast", "ma_slow", "volatility", "range"]
X = df[features]
y = df["target"]

# --------------------------------------------------
# RETRAIN CHECK
# --------------------------------------------------
def need_retrain():
    if not os.path.exists(MODEL_FILE):
        return True
    if not os.path.exists(LAST_TRAIN_FILE):
        return True
    last = datetime.fromisoformat(open(LAST_TRAIN_FILE).read())
    return (datetime.now() - last).total_seconds() > RETRAIN_HOURS * 3600

if need_retrain():
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=7,
        min_samples_leaf=20,
        random_state=42
    )
    model.fit(Xs, y)

    joblib.dump((model, scaler), MODEL_FILE)
    open(LAST_TRAIN_FILE, "w").write(datetime.now().isoformat())
else:
    model, scaler = joblib.load(MODEL_FILE)

# --------------------------------------------------
# PREDICT
# --------------------------------------------------
last = df[features].iloc[-1:].values
last_scaled = scaler.transform(last)

proba = model.predict_proba(last_scaled)[0]
pred = model.classes_[np.argmax(proba)]
confidence = np.max(proba)

# --------------------------------------------------
# POSITION STATE
# --------------------------------------------------
positions = mt5.positions_get(symbol=SYMBOL)
position = positions[0] if positions else None

signal = "NONE"
if confidence >= MIN_PROB:
    signal = "BUY" if pred == 1 else "SELL"

# --------------------------------------------------
# ATR FOR SL/TP
# --------------------------------------------------
atr = df["range"].rolling(14).mean().iloc[-1]
tick = mt5.symbol_info_tick(SYMBOL)

# --------------------------------------------------
# EXECUTION FUNCTIONS
# --------------------------------------------------
def open_trade(order_type):
    price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid
    sl = price - SL_ATR_MULT * atr if order_type == mt5.ORDER_TYPE_BUY else price + SL_ATR_MULT * atr
    tp = price + SL_ATR_MULT * atr * TP_RR if order_type == mt5.ORDER_TYPE_BUY else price - SL_ATR_MULT * atr * TP_RR

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": LOT,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "deviation": 10,
        "magic": MAGIC,
        "comment": "AI adaptive trade"
    }
    mt5.order_send(request)

def close_trade(pos):
    close_type = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
    price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": pos.volume,
        "type": close_type,
        "position": pos.ticket,
        "price": price,
        "deviation": 10,
        "magic": MAGIC,
        "comment": "AI close"
    }
    mt5.order_send(request)

# --------------------------------------------------
# TRADING LOGIC
# --------------------------------------------------
if position:
    if signal == "NONE":
        pass
    elif (signal == "BUY" and position.type == 1) or (signal == "SELL" and position.type == 0):
        close_trade(position)
        open_trade(mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL)
else:
    if signal == "BUY":
        open_trade(mt5.ORDER_TYPE_BUY)
    elif signal == "SELL":
        open_trade(mt5.ORDER_TYPE_SELL)

print(f"{datetime.now()} | Signal: {signal} | Confidence: {confidence:.2f}")
