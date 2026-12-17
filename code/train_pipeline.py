import os
import sys
import time
import json
import requests
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import shap
from joblib import Parallel, delayed
from dotenv import load_dotenv

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss
)

# Ensure local imports work whether run from project root or code/
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from deep_models import TorchSequenceClassifier

load_dotenv()

# 1. Configure Remote MLflow (DagsHub)
mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
mlflow.set_experiment("NIFTY50_CrossMarket_Direction")

# 2. Load & Clean Preprocessed Features
DATA_PATH = (
    "data/preprocess/features/nifty50_premarket_features.csv"
    if os.path.exists("data/preprocess/features/nifty50_premarket_features.csv")
    else "../data/preprocess/features/nifty50_premarket_features.csv"
)

df = pd.read_csv(DATA_PATH)
date_col = [c for c in df.columns if "date" in c.lower()][0]
df[date_col] = pd.to_datetime(df[date_col])
df = df.sort_values(date_col).reset_index(drop=True)

target_col = "target_up"
feature_cols = [c for c in df.columns if c not in [date_col, target_col]]

clean_df = df[[date_col] + feature_cols + [target_col]].dropna().reset_index(drop=True)
X = clean_df[feature_cols]
y = clean_df[target_col].astype(int)

# Chronological 80/20 Split
split_idx = int(len(clean_df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
tscv = TimeSeriesSplit(n_splits=5)

# 3. Define Existing Models + Deep Sequential Models + Hybrid Ensemble
l1_selector = SelectFromModel(
    LogisticRegression(penalty="l1", solver="liblinear", C=0.1, random_state=42),
    max_features=35
)

logreg_base = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=1000, C=0.5, random_state=42))
])

l1_selector = SelectFromModel(
    LogisticRegression(penalty="l1", solver="liblinear", C=0.5, random_state=42),
    max_features=35,
    threshold=-np.inf  # Never return 0 features; always take the top 35
)

xgb_pruned = Pipeline([
    ("scaler", StandardScaler()),  # Scale small return values before L1 selection
    ("select", l1_selector),
    ("clf", XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.02,
        subsample=0.7, colsample_bytree=0.6, min_child_weight=15,
        reg_alpha=1.0, reg_lambda=5.0, eval_metric="logloss", random_state=42,
        n_jobs=1
    ))
])

gru_base = TorchSequenceClassifier(
    arch="gru", seq_len=10, hidden_dim=32, dropout=0.35, epochs=45, random_state=42
)

models = {
    # --- Existing Tabular & Tree Models (6) ---
    "Baseline_LogReg_L2": logreg_base,
    "Sparse_LogReg_ElasticNet": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=0.5,
            C=0.05, max_iter=2000, random_state=42
        ))
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=15,
        max_features="sqrt", random_state=42, n_jobs=1
    ),
    "XGBoost_L1_Pruned": xgb_pruned,
    "LightGBM": LGBMClassifier(
        n_estimators=200, max_depth=3, num_leaves=7, learning_rate=0.02,
        subsample=0.7, colsample_bytree=0.5, min_child_samples=20,
        reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1, n_jobs=1
    ),
    "CatBoost": CatBoostClassifier(
        iterations=250, depth=4, learning_rate=0.02,
        l2_leaf_reg=10.0, random_seed=42, verbose=0, thread_count=1
    ),

    # --- Deep Learning Sequence Models (6) ---
    "LSTM_10d": TorchSequenceClassifier(
        arch="lstm", seq_len=10, hidden_dim=32, dropout=0.35, epochs=45, random_state=42
    ),
    "GRU_10d": TorchSequenceClassifier(
        arch="gru", seq_len=10, hidden_dim=32, dropout=0.35, epochs=45, random_state=42
    ),
    "BiLSTM_Attention_10d": TorchSequenceClassifier(
        arch="bilstm_attn", seq_len=10, hidden_dim=32, dropout=0.35, epochs=45, random_state=42
    ),
    "CNN_BiGRU_10d": TorchSequenceClassifier(
        arch="cnn_bigru", seq_len=10, hidden_dim=32, dropout=0.40, epochs=45, random_state=42
    ),
    "TCN_10d": TorchSequenceClassifier(
        arch="tcn", seq_len=10, hidden_dim=32, dropout=0.35, epochs=45, random_state=42
    ),
    "Transformer_10d": TorchSequenceClassifier(
        arch="transformer", seq_len=10, hidden_dim=32, dropout=0.35, epochs=45, random_state=42
    ),

    # --- Combined Hybrid Ensemble (Linear + Pruned Tree + Attention BiLSTM) ---
    "Hybrid_Ensemble_LogReg_XGB_BiLSTM": VotingClassifier(
        estimators=[
            ("lr", clone(logreg_base)),
            ("xgb", clone(xgb_pruned)),
            ("bilstm", TorchSequenceClassifier(arch="bilstm_attn", seq_len=10, hidden_dim=32, dropout=0.35, epochs=45, random_state=42))
        ],
        voting="soft",
        weights=[0.45, 0.30, 0.25]
    )
}


# 4. Worker Function for Parallel Execution
def evaluate_single_model(name, model_estimator, X_tr, y_tr, X_te, y_te, cv_splitter):
    t0 = time.time()
    cv_aucs = cross_val_score(model_estimator, X_tr, y_tr, cv=cv_splitter, scoring="roc_auc", n_jobs=1)
    cv_auc_mean = float(np.mean(cv_aucs))

    model_estimator.fit(X_tr, y_tr)

    train_preds = model_estimator.predict(X_tr)
    train_probs = model_estimator.predict_proba(X_tr)[:, 1]
    test_preds = model_estimator.predict(X_te)
    test_probs = model_estimator.predict_proba(X_te)[:, 1]

    elapsed = round(time.time() - t0, 2)
    metrics = {
        "cv_roc_auc": cv_auc_mean,
        "train_accuracy": float(accuracy_score(y_tr, train_preds)),
        "train_roc_auc": float(roc_auc_score(y_tr, train_probs)),
        "train_log_loss": float(log_loss(y_tr, train_probs)),
        "test_accuracy": float(accuracy_score(y_te, test_preds)),
        "test_precision": float(precision_score(y_te, test_preds, zero_division=0)),
        "test_recall": float(recall_score(y_te, test_preds, zero_division=0)),
        "test_f1": float(f1_score(y_te, test_preds, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_te, test_probs)),
        "test_log_loss": float(log_loss(y_te, test_probs)),
        "train_time_sec": elapsed,
    }
    return name, model_estimator, metrics


print(f"Running {len(models)} models in parallel across available CPU cores...")
parallel_start = time.time()

results = Parallel(n_jobs=-1, backend="loky")(
    delayed(evaluate_single_model)(name, est, X_train, y_train, X_test, y_test, tscv)
    for name, est in models.items()
)

print(f"All {len(models)} models finished parallel training & CV in {time.time() - parallel_start:.1f}s!")

# 5. Sequentially Log All Completed Runs to MLflow & Rank Champion
best_auc = -1.0
best_model_name = None
best_model_obj = None
best_run_id = None
leaderboard = []

for name, fitted_model, m in results:
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_param("model_name", name)
        mlflow.log_param("model_family", "DeepSequence" if "10d" in name else ("Ensemble" if "Hybrid" in name else "TabularML"))
        mlflow.log_param("num_features", len(feature_cols))
        mlflow.log_param("train_rows", len(X_train))
        mlflow.log_param("test_rows", len(X_test))

        for metric_key, metric_val in m.items():
            mlflow.log_metric(metric_key, metric_val)

        mlflow.sklearn.log_model(fitted_model, name="model", serialization_format="cloudpickle")

        leaderboard.append({
            "Model": name,
            "CV_AUC": round(m["cv_roc_auc"], 4),
            "Train_Acc": round(m["train_accuracy"], 4),
            "Test_Acc": round(m["test_accuracy"], 4),
            "Test_F1": round(m["test_f1"], 4),
            "Test_AUC": round(m["test_roc_auc"], 4),
            "Time(s)": m["train_time_sec"]
        })

        if m["test_roc_auc"] > best_auc:
            best_auc = m["test_roc_auc"]
            best_model_name = name
            best_model_obj = fitted_model
            best_run_id = run.info.run_id

# 6. Cross-Market Signal Ranking & SHAP Explainability on Overall Champion
MARKET_GROUPS = {
    "US Markets (S&P 500 / NASDAQ / Dow)": ["sp500_", "nasdaq_", "dow_jones_"],
    "European Markets (FTSE 100 / DAX / CAC 40)": ["ftse100_", "dax_", "cac40_"],
    "Asian Markets (Nikkei / Hang Seng / Shanghai)": ["nikkei225_", "hang_seng_", "shanghai_"],
    "Indian Indices (NIFTY 50 / SENSEX)": ["nifty50_", "sensex_"],
    "Macro & Volatility (India VIX / USD-INR)": ["india_vix_", "usd_inr_"]
}

if best_model_name in ["RandomForest", "LightGBM", "CatBoost"]:
    explainer = shap.TreeExplainer(best_model_obj)
    shap_vals = explainer.shap_values(X_test)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]
else:
    bg = shap.sample(X_train, min(80, len(X_train)), random_state=42)
    explainer = shap.Explainer(best_model_obj.predict_proba, bg)
    shap_vals = explainer(X_test.iloc[-100:]).values[:, :, 1]

mean_abs_shap = np.abs(shap_vals).mean(axis=0)
feature_importance_df = pd.DataFrame({
    "feature": feature_cols,
    "mean_abs_shap": mean_abs_shap
}).sort_values("mean_abs_shap", ascending=False)

market_signal_scores = {}
for group_name, prefixes in MARKET_GROUPS.items():
    mask = feature_importance_df["feature"].apply(lambda f: any(f.startswith(p) for p in prefixes))
    market_signal_scores[group_name] = float(feature_importance_df.loc[mask, "mean_abs_shap"].sum())

market_ranking = sorted(market_signal_scores.items(), key=lambda x: x[1], reverse=True)

# Explain latest trading day's prediction
latest_X = X.iloc[[-1]]
latest_date = str(clean_df[date_col].iloc[-1].date())
latest_prob_up = float(best_model_obj.predict_proba(latest_X)[0, 1])
latest_direction = "UP 🟢" if latest_prob_up >= 0.5 else "DOWN 🔴"

if best_model_name in ["RandomForest", "LightGBM", "CatBoost"]:
    latest_shap = explainer.shap_values(latest_X)
    if isinstance(latest_shap, list):
        latest_shap = latest_shap[1][0]
    elif latest_shap.ndim == 3:
        latest_shap = latest_shap[0, :, 1]
    else:
        latest_shap = latest_shap[0]
else:
    latest_shap = explainer(latest_X).values[0, :, 1]

latest_drivers = pd.DataFrame({
    "feature": feature_cols,
    "value": latest_X.values[0],
    "shap_impact": latest_shap
}).reindex(np.argsort(np.abs(latest_shap))[::-1])

with mlflow.start_run(run_id=best_run_id):
    feature_importance_df.to_csv("shap_feature_importance.csv", index=False)
    latest_drivers.to_csv("latest_prediction_explanation.csv", index=False)
    with open("market_signal_ranking.json", "w") as f:
        json.dump(dict(market_ranking), f, indent=2)
    mlflow.log_artifact("shap_feature_importance.csv", artifact_path="explainability")
    mlflow.log_artifact("latest_prediction_explanation.csv", artifact_path="explainability")
    mlflow.log_artifact("market_signal_ranking.json", artifact_path="explainability")

for tmp in ["shap_feature_importance.csv", "latest_prediction_explanation.csv", "market_signal_ranking.json"]:
    if os.path.exists(tmp):
        os.remove(tmp)

# 7. Send Telegram Comparison Alert
leaderboard_df = pd.DataFrame(leaderboard).sort_values("Test_AUC", ascending=False)
top_3_models_text = "\n".join([
    f"  {i+1}. `{row.Model}` — Acc: `{row.Test_Acc:.1%}` | AUC: `{row.Test_AUC:.3f}`"
    for i, (_, row) in enumerate(leaderboard_df.head(3).iterrows())
])

top_market = market_ranking[0][0]
top_3_drivers_text = "\n".join([
    f"  • `{row.feature}` = {row.value:.4f} (SHAP: {row.shap_impact:+.4f})"
    for _, row in latest_drivers.head(3).iterrows()
])

best_row = leaderboard_df.iloc[0]
msg = (
    f"📊 *NIFTY 50 Parallel Model Forecast ({latest_date})*\n"
    f"• *Predicted Direction:* {latest_direction} (Prob UP: `{latest_prob_up:.1%}`)\n"
    f"• *Champion Model:* `{best_model_name}` (Acc: `{best_row['Test_Acc']:.1%}`, AUC: `{best_row['Test_AUC']:.3f}`)\n\n"
    f"🏆 *Top 3 Models (Out of 10 Parallel Runs):*\n{top_3_models_text}\n\n"
    f"🌍 *Strongest Global Signal:* {top_market}\n"
    f"🔍 *Top Drivers Today:*\n{top_3_drivers_text}"
)

if os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"):
    resp = requests.post(
        f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendMessage",
        json={"chat_id": os.environ["TELEGRAM_CHAT_ID"], "text": msg, "parse_mode": "Markdown"}
    )
    print("\nTelegram Status:", resp.status_code)

print("\n=== PARALLEL 10-MODEL COMPARISON LEADERBOARD ===")
print(leaderboard_df.to_string(index=False))
print(f"\nOverall Champion: {best_model_name} (Test ROC-AUC: {best_auc:.4f})")