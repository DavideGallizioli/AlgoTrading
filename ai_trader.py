from tkinter import SE

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from datetime import date
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os

from config import *
from features import build_features

MODEL_FILE = "model.joblib"
LAST_TRAIN_FILE = "last_train.txt"
MAX_TRADES_PER_DAY = 3
TRADES_FILE = "daily_trades.txt"

LOGIN="99674127"
PASSWORD="5gBhcUCQ"
SERVER="MetaQuotes-Demo"

# --------------------------------------------------
# MT5 INIT
# --------------------------------------------------

#if not mt5.initialize():
#   raise RuntimeError("MT5 non inizializzato")

mt5.initialize(
    login=LOGIN,
    password=PASSWORD,
    server=SERVER
)

# --------------------------------------------------
# KILL SWITCH
# --------------------------------------------------
STOP_FILE = "STOP.txt"

def kill_switch_active():
    return os.path.exists(STOP_FILE)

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
# DAILY TRADE LIMIT
# --------------------------------------------------
def get_daily_trades():
    if not os.path.exists(TRADES_FILE):
        return 0, date.today().isoformat()

    count, saved_date = open(TRADES_FILE).read().split(",")
    return int(count), saved_date

def update_daily_trades():
    today = date.today().isoformat()
    count, saved_date = get_daily_trades()

    if saved_date != today:
        count = 0

    count += 1
    open(TRADES_FILE, "w").write(f"{count},{today}")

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
# LOG TRADES
# --------------------------------------------------
import csv

LOG_FILE = "trades_log.csv"

def log_trade(time, symbol, action, confidence, volume, price, sl, tp):
    file_exists = os.path.exists(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "time", "symbol", "action", "confidence",
                "volume", "price", "sl", "tp"
            ])
        writer.writerow([
            time, symbol, action, confidence,
            volume, price, sl, tp
        ])

# --------------------------------------------------
# EXECUTION FUNCTIONS
# --------------------------------------------------
def open_trade(order_type):
    count, saved_date = get_daily_trades()
    today = date.today().isoformat()

    if saved_date != today:
        count = 0

    if count >= MAX_TRADES_PER_DAY:
        print("Limite trade giornalieri raggiunto")
        return
    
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
    update_daily_trades()
    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        log_trade(
            time=datetime.now().isoformat(),
            symbol=SYMBOL,
            action="BUY" if order_type == mt5.ORDER_TYPE_BUY else "SELL",
            confidence=confidence,
            volume=LOT,
            price=price,
            sl=sl,
            tp=tp
        )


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
# KILL SWITCH CHECK (PRIMA DI TRADARE)
# --------------------------------------------------
if kill_switch_active():
    print("KILL SWITCH ATTIVO - trading bloccato")
    mt5.shutdown()
    exit()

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

