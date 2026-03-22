import os
import csv
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, date

import MetaTrader5 as mt5
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from config import *
from features import build_features, FEATURE_COLS

# --------------------------------------------------
# COSTANTI
# --------------------------------------------------
MODEL_FILE       = "model.joblib"
LAST_TRAIN_FILE  = "last_train.txt"
TRADES_FILE      = "daily_trades.txt"
LOG_FILE         = "trades_log.csv"
STOP_FILE        = "STOP.txt"
MAX_TRADES_PER_DAY = 3

LOGIN    = "10010191010"
PASSWORD = "*4XpHjRa"
SERVER   = "MetaQuotes-Demo"

# Soglia confidenza distinta per regime
MIN_PROB_TRENDING = 0.60
MIN_PROB_RANGING  = 0.72

# --------------------------------------------------
# KILL SWITCH
# --------------------------------------------------
def kill_switch_active():
    return os.path.exists(STOP_FILE)

# --------------------------------------------------
# MT5 INIT — con controllo errori
# --------------------------------------------------
ok = mt5.initialize(
    path=r"C:\Program Files\MetaTrader 5\terminal64.exe",
    login=int(LOGIN),
    password=PASSWORD,
    server=SERVER
)

if not ok:
    print(f"MT5 initialize failed: {mt5.last_error()}")
    exit()

account = mt5.account_info()
if account is None:
    print(f"Login failed: {mt5.last_error()}")
    mt5.shutdown()
    exit()

print(f"Connected: {account.login} | Balance: {account.balance} {account.currency}")

# Kill switch prima di tutto
if kill_switch_active():
    print("KILL SWITCH ACTIVE - EXITING")
    mt5.shutdown()
    exit()

# --------------------------------------------------
# DATI
# --------------------------------------------------
ok_sym = mt5.symbol_select(SYMBOL, True)
if not ok_sym:
    print(f"Symbol {SYMBOL} not available: {mt5.last_error()}")
    mt5.shutdown()
    exit()

tf_map = {"H1": mt5.TIMEFRAME_H1}
rates  = mt5.copy_rates_from_pos(SYMBOL, tf_map[TIMEFRAME], 0, 2000)

if rates is None or len(rates) == 0:
    print(f"No data from MT5: {mt5.last_error()}")
    mt5.shutdown()
    exit()

df = pd.DataFrame(rates)
df["time"] = pd.to_datetime(df["time"], unit="s")

cutoff = datetime.now() - timedelta(days=WINDOW_DAYS)
df = df[df["time"] >= cutoff].copy()

df = build_features(df)
df["target"] = np.where(df["close"].shift(-1) > df["close"], 1, -1)
df.dropna(inplace=True)

X = df[FEATURE_COLS]
y = df["target"]

# --------------------------------------------------
# REGIME DETECTION (ultima candela)
# --------------------------------------------------
last_regime  = int(df["regime"].iloc[-1])   # 1=trending, 0=ranging
regime_label = "trending" if last_regime == 1 else "ranging"
min_prob     = MIN_PROB_TRENDING if last_regime == 1 else MIN_PROB_RANGING

# --------------------------------------------------
# DAILY TRADE LIMIT
# --------------------------------------------------
def get_daily_trades():
    if not os.path.exists(TRADES_FILE):
        return 0, date.today().isoformat()
    with open(TRADES_FILE) as f:
        count, saved_date = f.read().split(",")
    return int(count), saved_date

def update_daily_trades():
    today        = date.today().isoformat()
    count, saved = get_daily_trades()
    count        = 0 if saved != today else count
    count       += 1
    with open(TRADES_FILE, "w") as f:
        f.write(f"{count},{today}")

# --------------------------------------------------
# RETRAIN CHECK
# --------------------------------------------------
def need_retrain():
    if not os.path.exists(MODEL_FILE):
        return True
    if not os.path.exists(LAST_TRAIN_FILE):
        return True
    with open(LAST_TRAIN_FILE) as f:
        last = datetime.fromisoformat(f.read())
    return (datetime.now() - last).total_seconds() > RETRAIN_HOURS * 3600

# --------------------------------------------------
# WALK-FORWARD VALIDATION
# --------------------------------------------------
def walk_forward_score(X, y, model_proto, n_splits=5):
    tscv   = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    for train_idx, test_idx in tscv.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        sc = StandardScaler()
        X_tr_s = pd.DataFrame(sc.fit_transform(X_tr), columns=FEATURE_COLS)
        X_te_s = pd.DataFrame(sc.transform(X_te),     columns=FEATURE_COLS)
        model_proto.fit(X_tr_s, y_tr)
        scores.append(model_proto.score(X_te_s, y_te))
    return np.mean(scores), np.std(scores)

# --------------------------------------------------
# ENSEMBLE MODEL
# --------------------------------------------------
def build_model():
    rf   = RandomForestClassifier(n_estimators=300, max_depth=7,
                                  min_samples_leaf=20, random_state=42, n_jobs=-1)
    xgb  = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                         use_label_encoder=False, eval_metric="logloss",
                         random_state=42, n_jobs=-1, verbosity=0)
    lgbm = LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05,
                          random_state=42, n_jobs=-1, verbose=-1)
    return VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgb), ("lgbm", lgbm)],
        voting="soft"   # usa le probabilità → confidence più affidabile
    )

if need_retrain():
    scaler = StandardScaler()
    Xs     = pd.DataFrame(scaler.fit_transform(X), columns=FEATURE_COLS)

    model = build_model()
    model.fit(Xs, y)

    # Walk-forward score (usa un modello separato per non sporcare quello finale)
    wf_mean, wf_std = walk_forward_score(X, y, build_model())
    print(f"Walk-forward accuracy: {wf_mean:.2%} ± {wf_std:.2%}")

    joblib.dump((model, scaler), MODEL_FILE)
    with open(LAST_TRAIN_FILE, "w") as f:
        f.write(datetime.now().isoformat())
else:
    model, scaler = joblib.load(MODEL_FILE)

# --------------------------------------------------
# PREDICT
# --------------------------------------------------
last_row    = df[FEATURE_COLS].iloc[-1:]          # ← DataFrame, non .values
last_scaled = scaler.transform(last_row)
last_scaled = pd.DataFrame(last_scaled, columns=FEATURE_COLS)  # ← mantieni i nomi

proba      = model.predict_proba(last_scaled)[0]
pred       = model.classes_[np.argmax(proba)]
confidence = np.max(proba)

# --------------------------------------------------
# SIGNAL — con soglia adattiva per regime
# --------------------------------------------------
positions = mt5.positions_get(symbol=SYMBOL)
position  = positions[0] if positions else None

signal = "NONE"
if confidence >= min_prob:
    signal = "BUY" if pred == 1 else "SELL"

# --------------------------------------------------
# ATR PER SL/TP
# --------------------------------------------------
atr  = df["range"].rolling(14).mean().iloc[-1]
tick = mt5.symbol_info_tick(SYMBOL)

# --------------------------------------------------
# LOG TRADE
# --------------------------------------------------
def log_trade(time, symbol, action, confidence, volume, price, sl, tp, regime):
    file_exists = os.path.exists(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "time", "symbol", "action", "confidence",
                "volume", "price", "sl", "tp", "regime"
            ])
        writer.writerow([time, symbol, action, f"{confidence:.4f}",
                         volume, price, sl, tp, regime])

# --------------------------------------------------
# METRICHE DAL LOG
# --------------------------------------------------
def print_metrics():
    if not os.path.exists(LOG_FILE):
        return
    log = pd.read_csv(LOG_FILE)
    if len(log) < 2:
        return
    log["pnl"] = log.apply(
        lambda r: r["tp"] - r["price"] if r["action"] == "BUY"
                  else r["price"] - r["tp"], axis=1
    )
    win_rate = (log["pnl"] > 0).mean()
    avg_pnl  = log["pnl"].mean()
    print(f"--- Stats ({len(log)} trades) ---")
    print(f"Win rate : {win_rate:.1%}")
    print(f"Avg PnL  : {avg_pnl:.5f}")
    print(f"Regime breakdown:\n{log.groupby('regime')['pnl'].mean().to_string()}")

# --------------------------------------------------
# EXECUTION FUNCTIONS
# --------------------------------------------------
def open_trade(order_type):
    count, saved_date = get_daily_trades()
    if saved_date != date.today().isoformat():
        count = 0

    if count >= MAX_TRADES_PER_DAY:
        print("Trade limit reached for today")
        return

    price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid
    sl    = price - SL_ATR_MULT * atr if order_type == mt5.ORDER_TYPE_BUY \
            else price + SL_ATR_MULT * atr
    tp    = price + SL_ATR_MULT * atr * TP_RR if order_type == mt5.ORDER_TYPE_BUY \
            else price - SL_ATR_MULT * atr * TP_RR

    request = {
        "action":    mt5.TRADE_ACTION_DEAL,
        "symbol":    SYMBOL,
        "volume":    LOT,
        "type":      order_type,
        "price":     price,
        "sl":        sl,
        "tp":        tp,
        "deviation": 10,
        "magic":     MAGIC,
        "comment":   f"AI {regime_label}"
    }

    result = mt5.order_send(request)   # ← una sola chiamata

    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        update_daily_trades()
        log_trade(
            time=datetime.now().isoformat(),
            symbol=SYMBOL,
            action="BUY" if order_type == mt5.ORDER_TYPE_BUY else "SELL",
            confidence=confidence,
            volume=LOT,
            price=price,
            sl=sl,
            tp=tp,
            regime=regime_label
        )
    else:
        print(f"Trade failed: {result}")


def close_trade(pos):
    close_type = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
    price      = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask

    request = {
        "action":    mt5.TRADE_ACTION_DEAL,
        "symbol":    SYMBOL,
        "volume":    pos.volume,
        "type":      close_type,
        "position":  pos.ticket,
        "price":     price,
        "deviation": 10,
        "magic":     MAGIC,
        "comment":   "AI close"
    }
    result = mt5.order_send(request)
    if not result or result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"Close failed: {result}")

# --------------------------------------------------
# TRADING LOGIC
# --------------------------------------------------
if position:
    if signal == "NONE":
        pass
    elif (signal == "BUY" and position.type == 1) or \
         (signal == "SELL" and position.type == 0):
        close_trade(position)
        open_trade(mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL)
else:
    if signal == "BUY":
        open_trade(mt5.ORDER_TYPE_BUY)
    elif signal == "SELL":
        open_trade(mt5.ORDER_TYPE_SELL)

# --------------------------------------------------
# OUTPUT FINALE
# --------------------------------------------------
print(
    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
    f"Signal: {signal:4s} | "
    f"Confidence: {confidence:.2%} | "
    f"Threshold: {min_prob:.0%} | "
    f"Regime: {regime_label}"
)

print_metrics()

mt5.shutdown()
