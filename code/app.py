import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="NIFTY 50 Cross-Market AI",
    page_icon="📈",
    layout="wide",
)
st.title("📈 NIFTY 50 Direction Predictor & Cross-Market AI")
st.caption("2-Model Hybrid (`LogReg_L2` + `GRU_10d`) • Technical Confluence • Paper-Trading Ledger • MLflow & SHAP")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "data" / "predictions"
LOG_PATH = PRED_DIR / "prediction_log.csv"
BOOK_PATH = PRED_DIR / "trade_book.csv"


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def get_secret(key: str):
    val = os.getenv(key)
    if val:
        return val
    try:
        return st.secrets.get(key)
    except Exception:
        return None


if st.button("🔄 Refresh Data"):
    st.cache_data.clear()
    st.rerun()

tab_live, tab_book, tab_mlflow = st.tabs([
    "🎯 Live Signal & Accuracy",
    "💼 Paper-Trading Ledger",
    "🧪 MLflow & SHAP Explainability",
])

# ---------------------------------------------------------
# TAB 1: LIVE HYBRID SIGNAL, CONFLUENCE & ACCURACY
# ---------------------------------------------------------
with tab_live:
    log_df = load_csv(LOG_PATH)
    if log_df.empty:
        st.warning(f"No prediction log found at `{LOG_PATH}` yet. Run `python code/live_hybrid.py` first.")
    else:
        log_df["data_as_of_dt"] = pd.to_datetime(log_df["data_as_of"], errors="coerce")
        log_df = log_df.sort_values("data_as_of_dt").reset_index(drop=True)
        latest = log_df.iloc[-1]

        st.subheader(f"Latest Signal (Data As Of: `{latest['data_as_of']}`)")
        c1, c2, c3, c4, c5 = st.columns(5)

        hybrid_prob = float(latest["hybrid_prob_up"]) if pd.notna(latest.get("hybrid_prob_up")) else np.nan
        lr_prob = float(latest["logreg_prob_up"]) if pd.notna(latest.get("logreg_prob_up")) else np.nan
        gru_prob = float(latest["gru_prob_up"]) if pd.notna(latest.get("gru_prob_up")) else np.nan
        pred_dir = str(latest.get("predicted_direction", "—"))
        signal = str(latest.get("confluence_signal", "—")) if pd.notna(latest.get("confluence_signal")) else "—"

        c1.metric("Hybrid Prob UP", f"{hybrid_prob:.1%}" if pd.notna(hybrid_prob) else "—", pred_dir)
        c2.metric("LogReg_L2", f"{lr_prob:.1%}" if pd.notna(lr_prob) else "—")
        c3.metric("GRU_10d", f"{gru_prob:.1%}" if pd.notna(gru_prob) else "—")
        c4.metric("Confluence Call", signal)
        c5.metric(
            "Model CV / Test AUC",
            f"{float(latest['cv_auc']):.3f}" if pd.notna(latest.get("cv_auc")) else "—",
            f"Test: {float(latest['test_auc']):.3f}" if pd.notna(latest.get("test_auc")) else None,
        )

        if any(col in log_df.columns for col in ["nifty_close", "ema_20", "rsi_14", "macd_hist"]):
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("NIFTY Close", f"{float(latest['nifty_close']):,.2f}" if pd.notna(latest.get("nifty_close")) else "—")
            t2.metric("EMA-20", f"{float(latest['ema_20']):,.2f}" if pd.notna(latest.get("ema_20")) else "—")
            t3.metric("RSI-14", f"{float(latest['rsi_14']):.2f}" if pd.notna(latest.get("rsi_14")) else "—")
            t4.metric("MACD Hist", f"{float(latest['macd_hist']):+.2f}" if pd.notna(latest.get("macd_hist")) else "—")

        st.divider()

        scored = log_df[log_df["is_correct"].notna()].copy() if "is_correct" in log_df.columns else pd.DataFrame()
        if not scored.empty:
            scored["is_correct_int"] = scored["is_correct"].astype(int)
            scored["rolling_acc"] = scored["is_correct_int"].expanding().mean() * 100.0
            m1, m2, m3 = st.columns(3)
            m1.metric("Scored Sessions", len(scored))
            m2.metric("Correct Calls", int(scored["is_correct_int"].sum()))
            m3.metric("Cumulative Live Accuracy", f"{scored['is_correct_int'].mean():.2%}")

            fig_acc = px.line(scored, x="data_as_of", y="rolling_acc", markers=True, title="Cumulative Live Accuracy (%)")
            st.plotly_chart(fig_acc, use_container_width=True)
        else:
            st.info("Waiting for the first closed NIFTY 50 session to score live accuracy.")

        display_cols = [c for c in log_df.columns if c != "data_as_of_dt"]
        st.dataframe(log_df[display_cols].sort_values("data_as_of", ascending=False), use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 2: PAPER-TRADING LEDGER
# ---------------------------------------------------------
with tab_book:
    book_df = load_csv(BOOK_PATH)
    if book_df.empty:
        st.info("No paper trades booked yet. Trades are logged automatically when `confluence_signal` is `BUY` or `SELL`.")
    else:
        closed = book_df[book_df["status"].astype(str).str.upper() == "CLOSED"].copy()
        open_trades = book_df[book_df["status"].astype(str).str.upper() == "OPEN"]

        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Total Booked", len(book_df), f"{len(open_trades)} open")
        p2.metric("Closed Trades", len(closed))

        if not closed.empty:
            pnl = closed["pts_pnl"].astype(float)
            cum_pnl = pnl.cumsum()
            wins = pnl[pnl > 0]
            losses = pnl[pnl < 0]
            win_rate = len(wins) / len(pnl)
            pf = (wins.sum() / abs(losses.sum())) if losses.sum() != 0 else np.inf
            max_dd = (cum_pnl.cummax() - cum_pnl).max()

            p3.metric("Win Rate", f"{win_rate:.1%}")
            p4.metric("Cumulative PnL", f"{cum_pnl.iloc[-1]:+.2f} pts")
            p5.metric("Profit Factor / Max DD", f"{pf:.2f}" if np.isfinite(pf) else "∞", f"DD: {max_dd:.1f} pts")

            closed["cum_pts_calc"] = cum_pnl
            fig_pnl = px.line(closed, x="trade_date", y="cum_pts_calc", markers=True, title="Cumulative Paper-Trade PnL (Index Points)")
            st.plotly_chart(fig_pnl, use_container_width=True)
        else:
            p3.metric("Win Rate", "—")
            p4.metric("Cumulative PnL", "0.00 pts")
            p5.metric("Profit Factor", "—")
            st.info("Booked trade(s) are currently OPEN and waiting for the next session close.")

        st.dataframe(book_df.sort_values("signal_date", ascending=False), use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# TAB 3: MLFLOW LEADERBOARD & SHAP EXPLAINABILITY
# ---------------------------------------------------------
with tab_mlflow:
    tracking_uri = get_secret("MLFLOW_TRACKING_URI")
    ml_user = get_secret("MLFLOW_TRACKING_USERNAME")
    ml_pass = get_secret("MLFLOW_TRACKING_PASSWORD")

    if not tracking_uri:
        st.info("Set `MLFLOW_TRACKING_URI` in `.env` or Streamlit Cloud secrets to load the MLflow & SHAP tab.")
    else:
        import mlflow

        if ml_user and ml_pass:
            os.environ["MLFLOW_TRACKING_USERNAME"] = ml_user
            os.environ["MLFLOW_TRACKING_PASSWORD"] = ml_pass

        mlflow.set_tracking_uri(tracking_uri)
        experiment = mlflow.get_experiment_by_name("NIFTY50_CrossMarket_Direction")

        if experiment is None:
            st.warning("MLflow experiment `NIFTY50_CrossMarket_Direction` not found yet.")
        else:
            runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
            if runs.empty:
                st.warning("No MLflow runs found yet. Run `train_pipeline.py` first.")
            else:
                latest_runs = runs.sort_values("start_time", ascending=False).drop_duplicates(subset=["tags.mlflow.runName"])
                st.subheader("1. Model Comparison Leaderboard (MLflow Tracked)")
                cols = [
                    "tags.mlflow.runName",
                    "params.model_family",
                    "metrics.cv_roc_auc",
                    "metrics.train_accuracy",
                    "metrics.test_accuracy",
                    "metrics.test_f1",
                    "metrics.test_roc_auc",
                    "metrics.train_time_sec",
                ]
                avail_cols = [c for c in cols if c in latest_runs.columns]
                sort_col = "metrics.cv_roc_auc" if "metrics.cv_roc_auc" in avail_cols else "metrics.test_roc_auc"
                leaderboard = latest_runs[avail_cols].sort_values(sort_col, ascending=False)
                st.dataframe(leaderboard, use_container_width=True, hide_index=True)

                best_row = leaderboard.iloc[0]
                best_run_id = latest_runs.loc[leaderboard.index[0], "run_id"]
                best_model_name = best_row["tags.mlflow.runName"]

                st.success(
                    f"Champion Model (by CV AUC): **{best_model_name}** | "
                    f"CV ROC-AUC: **{best_row.get('metrics.cv_roc_auc', float('nan')):.4f}** | "
                    f"Test ROC-AUC: **{best_row.get('metrics.test_roc_auc', float('nan')):.4f}**"
                )

                try:
                    client = mlflow.tracking.MlflowClient()
                    local_dir = client.download_artifacts(best_run_id, "explainability")

                    with open(os.path.join(local_dir, "market_signal_ranking.json")) as f:
                        market_signals = json.load(f)

                    feat_imp_df = pd.read_csv(os.path.join(local_dir, "shap_feature_importance.csv"))
                    latest_exp_df = pd.read_csv(os.path.join(local_dir, "latest_prediction_explanation.csv"))

                    col1, col2 = st.columns(2)
                    with col1:
                        st.subheader("2. Strongest International Market Signals")
                        mkt_df = pd.DataFrame({
                            "Market Region": list(market_signals.keys()),
                            "Cumulative SHAP Predictive Power": list(market_signals.values()),
                        }).sort_values("Cumulative SHAP Predictive Power", ascending=True)
                        st.plotly_chart(px.bar(mkt_df, x="Cumulative SHAP Predictive Power", y="Market Region", orientation="h"), use_container_width=True)

                    with col2:
                        st.subheader("3. Top Cross-Market Features (Global SHAP)")
                        top_feats = feat_imp_df.head(12).sort_values("mean_abs_shap", ascending=True)
                        st.plotly_chart(px.bar(top_feats, x="mean_abs_shap", y="feature", orientation="h"), use_container_width=True)

                    st.subheader("4. Factors Driving the Latest NIFTY 50 Prediction")
                    top_local = latest_exp_df.head(10).copy()
                    top_local["Direction Push"] = top_local["shap_impact"].apply(lambda v: "Bullish (UP)" if v > 0 else "Bearish (DOWN)")
                    fig_local = px.bar(
                        top_local.sort_values("shap_impact"),
                        x="shap_impact",
                        y="feature",
                        color="Direction Push",
                        color_discrete_map={"Bullish (UP)": "#00CC96", "Bearish (DOWN)": "#EF553B"},
                        orientation="h",
                    )
                    st.plotly_chart(fig_local, use_container_width=True)
                except Exception as exc:
                    st.info(f"SHAP explainability artifacts not available for `{best_model_name}` ({exc}).")