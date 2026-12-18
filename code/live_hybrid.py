import os
import sys
import subprocess
from datetime import datetime, timezone, timedelta

import requests
import pandas as pd
import numpy as np
from dotenv import load_dotenv

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from deep_models import TorchSequenceClassifier

load_dotenv()

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "preprocess", "features", "nifty50_premarket_features.csv")
LOG_DIR = os.path.join(PROJECT_ROOT, "data", "predictions")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "prediction_log.csv")


def refresh_live_data():
    """Runs download_data.py and preprocess.py so features are always current."""
    py_exe = sys.executable
    print("1/2 Downloading latest market data...")
    subprocess.run([py_exe, os.path.join(PROJECT_ROOT, "code", "download_data.py")], check=True)
    print("2/2 Rebuilding pre-market features...")
    subprocess.run([py_exe, os.path.join(PROJECT_ROOT, "code", "preprocess.py")], check=True)


def backfill_prediction_log(log_path: str, project_root: str):
    """Scores past predictions in prediction_log.csv using actual NIFTY 50 Open/Close."""
    if not os.path.exists(log_path):
        return None

    nifty_path = os.path.join(project_root, "data", "preprocess", "nifty50.csv")
    if not os.path.exists(nifty_path):
        return None

    log_df = pd.read_csv(log_path)
    nifty_df = pd.read_csv(nifty_path)
    nifty_df["Date"] = pd.to_datetime(nifty_df["Date"])
    nifty_df = nifty_df.sort_values("Date").reset_index(drop=True)

    # Compute actual session direction matching preprocess.py (Close > Open)
    nifty_df["actual_dir"] = np.where(nifty_df["Close"] > nifty_df["Open"], "UP", "DOWN")

    # Ensure columns exist as object/nullable so strings and ints mix cleanly
    for col in ["actual_date", "actual_direction", "is_correct"]:
        if col not in log_df.columns:
            log_df[col] = pd.NA

    updated_count = 0
    for idx, row in log_df.iterrows():
        if pd.notna(row["actual_direction"]) and str(row["actual_direction"]).strip() != "":
            continue  # Already scored

        as_of_dt = pd.to_datetime(row["data_as_of"])
        # Find the first NIFTY trading session strictly AFTER data_as_of
        future_sessions = nifty_df[nifty_df["Date"] > as_of_dt]
        if future_sessions.empty:
            continue  # Target session hasn't closed / updated in nifty50.csv yet

        target_row = future_sessions.iloc[0]
        actual_dir = target_row["actual_dir"]
        pred_dir = str(row["predicted_direction"]).strip().upper()

        log_df.at[idx, "actual_date"] = str(target_row["Date"].date())
        log_df.at[idx, "actual_direction"] = actual_dir
        log_df.at[idx, "is_correct"] = int(pred_dir == actual_dir)
        updated_count += 1

    log_df.to_csv(log_path, index=False)

    scored = log_df[log_df["is_correct"].notna()]
    live_acc = None
    if not scored.empty:
        live_acc = float(scored["is_correct"].astype(int).mean())
        print(
            f"Backfill complete ({updated_count} newly scored) | "
            f"Live Accuracy: {live_acc:.2%} ({int(scored['is_correct'].astype(int).sum())}/{len(scored)} days)"
        )
    else:
        print("Backfill complete: waiting for the next closed NIFTY session to score.")

    return live_acc

def compute_technical_confluence(project_root: str, hybrid_prob: float) -> dict:
    """Computes EMA-20, EMA-50, RSI-14, and MACD on the latest NIFTY 50 close."""
    nifty_path = os.path.join(project_root, "data", "preprocess", "nifty50.csv")
    nifty_df = pd.read_csv(nifty_path)
    nifty_df["Date"] = pd.to_datetime(nifty_df["Date"])
    nifty_df = nifty_df.sort_values("Date").reset_index(drop=True)

    close = nifty_df["Close"].astype(float)

    # Moving Averages
    ema_20 = close.ewm(span=20, adjust=False).mean()
    ema_50 = close.ewm(span=50, adjust=False).mean()

    # RSI (14) using Wilder's smoothing
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))

    # MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema_12 - ema_26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    last_close = float(close.iloc[-1])
    last_ema20 = float(ema_20.iloc[-1])
    last_ema50 = float(ema_50.iloc[-1])
    last_rsi = float(rsi_14.iloc[-1])
    last_macd_hist = float(macd_hist.iloc[-1])

    above_ema20 = last_close > last_ema20
    if hybrid_prob >= 0.58 and above_ema20 and last_rsi < 70:
        signal = "BUY"
    elif hybrid_prob <= 0.42 and (not above_ema20) and last_rsi > 30:
        signal = "SELL"
    else:
        signal = "HOLD"

    return {
        "nifty_close": round(last_close, 2),
        "ema_20": round(last_ema20, 2),
        "ema_50": round(last_ema50, 2),
        "rsi_14": round(last_rsi, 2),
        "macd_hist": round(last_macd_hist, 2),
        "trend": "BULLISH" if above_ema20 else "BEARISH",
        "confluence_signal": signal,
    }


# Refresh CSVs first so predictions aren't stuck on stale data
refresh_live_data()

df = pd.read_csv(DATA_PATH)
date_col = [c for c in df.columns if "date" in c.lower()][0]
df[date_col] = pd.to_datetime(df[date_col])
df = df.sort_values(date_col).reset_index(drop=True)

target_col = "target_up"
feature_cols = [c for c in df.columns if c not in [date_col, target_col]]
clean_df = df[[date_col] + feature_cols + [target_col]].dropna().reset_index(drop=True)

latest_data_date = clean_df[date_col].iloc[-1].date()
print(f"\nLatest row in dataset: {latest_data_date} | Total usable rows: {len(clean_df)}")

X = clean_df[feature_cols]
y = clean_df[target_col].astype(int)

# Chronological 80/20 evaluation split
split_idx = int(len(clean_df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# 2-Model Hybrid: Regularized Linear + 10-Day GRU
logreg_l2 = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42)),
])

gru_10d = TorchSequenceClassifier(
    arch="gru",
    seq_len=10,
    hidden_dim=32,
    dropout=0.35,
    epochs=45,
    random_state=42,
)

hybrid_model = VotingClassifier(
    estimators=[("logreg", logreg_l2), ("gru", gru_10d)],
    voting="soft",
    weights=[0.55, 0.45],
)

# 1. Honest walk-forward validation on training window
tscv = TimeSeriesSplit(n_splits=5)
cv_aucs = cross_val_score(hybrid_model, X_train, y_train, cv=tscv, scoring="roc_auc", n_jobs=1)

# 2. Fit on train & check holdout metrics next to majority baseline
hybrid_model.fit(X_train, y_train)
test_probs = hybrid_model.predict_proba(X_test)[:, 1]
test_preds = (test_probs >= 0.5).astype(int)
majority_acc = max(y_test.mean(), 1.0 - y_test.mean())

print("\n=== 2-MODEL HYBRID EVALUATION (LogReg_L2 + GRU_10d) ===")
print(f"5-Fold Walk-Forward CV AUC : {cv_aucs.mean():.4f}")
print(f"Holdout Test AUC           : {roc_auc_score(y_test, test_probs):.4f}")
print(f"Holdout Test Accuracy      : {accuracy_score(y_test, test_preds):.2%} (Majority baseline: {majority_acc:.2%})")
print(f"Confusion Matrix [TN, FP / FN, TP]:\n{confusion_matrix(y_test, test_preds)}")

# 3. Retrain on ALL available rows up to today for the live prediction
hybrid_model.fit(X, y)
latest_X = X.iloc[[-1]]

lr_prob = float(hybrid_model.named_estimators_["logreg"].predict_proba(latest_X)[0, 1])
gru_prob = float(hybrid_model.named_estimators_["gru"].predict_proba(latest_X)[0, 1])
hybrid_prob = float(hybrid_model.predict_proba(latest_X)[0, 1])
direction = "UP 🟢" if hybrid_prob >= 0.5 else "DOWN 🔴"

tech = compute_technical_confluence(PROJECT_ROOT, hybrid_prob)

print("\n=== TECHNICAL CONFLUENCE ===")
print(f"NIFTY Close : {tech['nifty_close']} | EMA-20: {tech['ema_20']} ({tech['trend']}) | EMA-50: {tech['ema_50']}")
print(f"RSI (14)    : {tech['rsi_14']} | MACD Hist: {tech['macd_hist']:+.2f}")
print(f"FINAL CALL  : {tech['confluence_signal']}")

print("\n=== LIVE NEXT-SESSION PREDICTION ===")
print(f"Data As Of         : {latest_data_date}")
print(f"LogReg_L2 Prob UP  : {lr_prob:.1%}")
print(f"GRU_10d Prob UP    : {gru_prob:.1%}")
print(f"HYBRID Prob UP     : {hybrid_prob:.1%} -> Predicted: {direction}")

# Save daily prediction ledger to CSV for ongoing performance analysis
ist_now = datetime.now(timezone(timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M:%S IST")

new_row = {
    "run_timestamp_ist": ist_now,
    "data_as_of": str(latest_data_date),
    "logreg_prob_up": round(lr_prob, 4),
    "gru_prob_up": round(gru_prob, 4),
    "hybrid_prob_up": round(hybrid_prob, 4),
    "predicted_direction": "UP" if hybrid_prob >= 0.5 else "DOWN",
    "predicted_up_int": int(hybrid_prob >= 0.5),
    "cv_auc": round(float(cv_aucs.mean()), 4),
    "test_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
    "test_acc": round(float(accuracy_score(y_test, test_preds)), 4),
    "actual_direction": "",   # Backfilled once next session closes
    "is_correct": "",
    "nifty_close": tech["nifty_close"],
    "ema_20": tech["ema_20"],
    "rsi_14": tech["rsi_14"],
    "macd_hist": tech["macd_hist"],
    "confluence_signal": tech["confluence_signal"],
}

new_df = pd.DataFrame([new_row])

if os.path.exists(LOG_PATH):
    existing_df = pd.read_csv(LOG_PATH)
    # Replace row if today's data_as_of was already logged, otherwise append
    existing_df = existing_df[existing_df["data_as_of"].astype(str) != str(latest_data_date)]
    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
else:
    combined_df = new_df

combined_df = combined_df.sort_values("data_as_of").reset_index(drop=True)
combined_df.to_csv(LOG_PATH, index=False)
print(f"Saved prediction log to: {LOG_PATH} (total logged days: {len(combined_df)})")

# Score any newly completed sessions after LOG_PATH and today's row are saved
live_acc = backfill_prediction_log(LOG_PATH, PROJECT_ROOT)

# 4. Optional Telegram Alert
msg = (
    f"📊 *NIFTY 50 Live 2-Model Hybrid Forecast*\n"
    f"• *Data As Of:* `{latest_data_date}`\n"
    f"• *Predicted Direction:* {direction} (`{hybrid_prob:.1%}` Prob UP)\n"
    f"• *LogReg_L2:* `{lr_prob:.1%}` | *GRU_10d:* `{gru_prob:.1%}`\n"
    f"• *CV AUC:* `{cv_aucs.mean():.3f}` | *Test AUC:* `{roc_auc_score(y_test, test_probs):.3f}`"
    f"• *Confluence Call:* `{tech['confluence_signal']}` ({tech['trend']} vs EMA-20 `{tech['ema_20']}`)\n"
    f"• *RSI-14:* `{tech['rsi_14']}` | *MACD Hist:* `{tech['macd_hist']:+.2f}`\n"
)

if os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"):
    resp = requests.post(
        f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage",
        json={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": msg, "parse_mode": "Markdown"},
    )
    print("Telegram Status:", resp.status_code)