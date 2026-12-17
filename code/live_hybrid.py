import os
import sys
import subprocess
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


def refresh_live_data():
    """Runs download_data.py and preprocess.py so features are always current."""
    py_exe = sys.executable
    print("1/2 Downloading latest market data...")
    subprocess.run([py_exe, os.path.join(PROJECT_ROOT, "code", "download_data.py")], check=True)
    print("2/2 Rebuilding pre-market features...")
    subprocess.run([py_exe, os.path.join(PROJECT_ROOT, "code", "preprocess.py")], check=True)


# Refresh CSVs first so predictions aren't stuck on stale October data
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

print("\n=== LIVE NEXT-SESSION PREDICTION ===")
print(f"Data As Of         : {latest_data_date}")
print(f"LogReg_L2 Prob UP  : {lr_prob:.1%}")
print(f"GRU_10d Prob UP    : {gru_prob:.1%}")
print(f"HYBRID Prob UP     : {hybrid_prob:.1%} -> Predicted: {direction}")

# 4. Optional Telegram Alert
msg = (
    f"📊 *NIFTY 50 Live 2-Model Hybrid Forecast*\n"
    f"• *Data As Of:* `{latest_data_date}`\n"
    f"• *Predicted Direction:* {direction} (`{hybrid_prob:.1%}` Prob UP)\n"
    f"• *LogReg_L2:* `{lr_prob:.1%}` | *GRU_10d:* `{gru_prob:.1%}`\n"
    f"• *CV AUC:* `{cv_aucs.mean():.3f}` | *Test AUC:* `{roc_auc_score(y_test, test_probs):.3f}`"
)

if os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"):
    resp = requests.post(
        f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage",
        json={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": msg, "parse_mode": "Markdown"},
    )
    print("Telegram Status:", resp.status_code)