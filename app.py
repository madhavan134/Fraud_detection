from datetime import datetime
import os
import sqlite3
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

# -----------------------------------------------------------------------------
# 1. Page Config & Model Loading
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Real-Time Fraud Detection Engine",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "fraud_model.pkl")

DATA_DIR = os.path.join(os.path.expanduser("~"), "fraud_detection_data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "fraud_audit_logs.db")


@st.cache_resource
def load_model_artifact(path: str = MODEL_PATH):
    loaded = joblib.load(path)
    if isinstance(loaded, dict):
        return loaded["pipeline"], float(loaded.get("threshold", 0.65))
    return loaded, 0.65


try:
    model_pipeline, default_threshold = load_model_artifact(MODEL_PATH)
except FileNotFoundError:
    st.error(f"Model file `{MODEL_PATH}` not found. Place `fraud_model.pkl` in the same folder as `app.py`.")
    st.stop()


# -----------------------------------------------------------------------------
# 2. Pre-Authorization Feature Projection (Zero Post-Settlement Input Needed)
# -----------------------------------------------------------------------------
def prepare_pre_auth_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df[["type", "amount", "oldbalanceOrg", "oldbalanceDest"]].copy()
    is_outgoing = data["type"].isin(["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"])
    is_cash_in = data["type"] == "CASH_IN"

    # Orig: decreases on outgoing transactions, increases on CASH_IN
    data["newbalanceOrig"] = np.where(
        is_outgoing,
        np.maximum(0.0, data["oldbalanceOrg"] - data["amount"]),
        np.where(is_cash_in, data["oldbalanceOrg"] + data["amount"], data["oldbalanceOrg"]),
    )

    # Dest: decreases on CASH_IN (floored at 0), increases on TRANSFER/CASH_OUT
    data["newbalanceDest"] = np.where(
        is_cash_in,
        np.maximum(0.0, data["oldbalanceDest"] - data["amount"]),
        np.where(
            data["type"].isin(["TRANSFER", "CASH_OUT"]),
            data["oldbalanceDest"] + data["amount"],
            data["oldbalanceDest"],
        ),
    )
    return data


# -----------------------------------------------------------------------------
# 3. Exact Tree Shapley Computation (DLL-Safe via Native XGBoost Engine)
# -----------------------------------------------------------------------------
def compute_shapley_contributions(pipeline, input_df: pd.DataFrame) -> pd.DataFrame:
    X_transformed = input_df.copy()
    for _, step in pipeline.steps[:-1]:
        X_transformed = step.transform(X_transformed)

    prep_step = pipeline.named_steps.get("prep", pipeline.steps[-2][1])
    raw_names = prep_step.get_feature_names_out()
    clean_names = [name.replace("num__", "").replace("cat__", "") for name in raw_names]
    classifier = pipeline.steps[-1][1]

    if hasattr(classifier, "get_booster"):
        dmat = xgb.DMatrix(X_transformed, feature_names=clean_names)
        contribs = classifier.get_booster().predict(dmat, pred_contribs=True)[0]
        shap_vals = contribs[:-1]
    elif hasattr(classifier, "coef_"):
        shap_vals = np.asarray(X_transformed)[0] * classifier.coef_[0]
    else:
        shap_vals = classifier.feature_importances_ * np.sign(np.asarray(X_transformed)[0])

    return (
        pd.DataFrame({
            "Feature": clean_names,
            "Shapley Value (Log-Odds)": shap_vals,
            "Impact": np.where(
                shap_vals > 0.01,
                "🔴 Increases Fraud Risk",
                np.where(shap_vals < -0.01, "🟢 Reduces Fraud Risk", "⚪ Neutral"),
            ),
        })
        .sort_values(by="Shapley Value (Log-Odds)", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )


def plot_shapley_bar(shap_df: pd.DataFrame):
    top_df = shap_df.head(10).iloc[::-1]
    colors = ["#D9534F" if val > 0 else "#2E7D32" for val in top_df["Shapley Value (Log-Odds)"]]

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.barh(top_df["Feature"], top_df["Shapley Value (Log-Odds)"], color=colors)
    ax.axvline(0, color="#555555", linewidth=0.9, linestyle="--")
    ax.set_xlabel("Shapley Value (Log-Odds Impact)")
    ax.set_title("Top Feature Risk Contributions", fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    plt.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# 4. SQLite Audit Logger (Explicit SQL Inserts & Safe Persistence)
# -----------------------------------------------------------------------------
TABLE_SCHEMA = {
    "timestamp": "TEXT",
    "tx_type": "TEXT",
    "amount": "REAL",
    "oldbalanceOrg": "REAL",
    "oldbalanceDest": "REAL",
    "projected_newbalanceOrig": "REAL",
    "projected_newbalanceDest": "REAL",
    "fraud_probability": "REAL",
    "threshold": "REAL",
    "decision": "TEXT",
}


def init_db():
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                tx_type TEXT,
                amount REAL,
                oldbalanceOrg REAL,
                oldbalanceDest REAL,
                projected_newbalanceOrig REAL,
                projected_newbalanceDest REAL,
                fraud_probability REAL,
                threshold REAL,
                decision TEXT
            )
        """)
        existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(audit_logs)").fetchall()}
        for col_name, col_type in TABLE_SCHEMA.items():
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE audit_logs ADD COLUMN {col_name} {col_type}")
        conn.commit()
    finally:
        conn.close()


def log_predictions(scored_df: pd.DataFrame, threshold: float) -> int:
    init_db()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows_to_insert = [
        (
            now_str,
            str(row["type"]),
            float(row["amount"]),
            float(row["oldbalanceOrg"]),
            float(row["oldbalanceDest"]),
            float(row["newbalanceOrig"]),
            float(row["newbalanceDest"]),
            float(row["fraud_probability"]),
            float(threshold),
            str(row["decision"]),
        )
        for _, row in scored_df.iterrows()
    ]

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executemany(
            """
            INSERT INTO audit_logs (
                timestamp, tx_type, amount, oldbalanceOrg, oldbalanceDest,
                projected_newbalanceOrig, projected_newbalanceDest,
                fraud_probability, threshold, decision
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()
        return len(rows_to_insert)
    finally:
        conn.close()


init_db()


# -----------------------------------------------------------------------------
# 5. Sidebar & Main Tabs
# -----------------------------------------------------------------------------
st.sidebar.header("⚙️ Decision Engine Settings")
threshold = st.sidebar.slider("Fraud Probability Threshold", 0.05, 0.95, default_threshold, 0.05)
st.sidebar.info(
    "**Pre-Auth Mode Active:** Only pre-transaction fields (`type`, `amount`, `oldbalanceOrg`, `oldbalanceDest`) are requested."
)
st.sidebar.caption(f"🗄️ Audit DB: `{DB_PATH}`")

st.title("🛡️ Real-Time Transaction Fraud Detection")
tab_single, tab_batch, tab_logs = st.tabs(
    ["⚡ Single Transaction Check", "📂 Batch CSV Scoring", "🗄️ SQL Audit Logs"]
)

with tab_single:
    st.subheader("Initiate Transaction Pre-Authorization Check")
    with st.form("single_tx_form"):
        col1, col2 = st.columns(2)
        with col1:
            tx_type = st.selectbox("Transaction Type", ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"])
            amount = st.number_input("Transaction Amount", min_value=0.0, value=250000.0, step=1000.0, format="%.2f")
        with col2:
            oldbalance_org = st.number_input(
                "Origin Account Pre-Transaction Balance (oldbalanceOrg)",
                min_value=0.0,
                value=250000.0,
                step=1000.0,
                format="%.2f",
            )
            oldbalance_dest = st.number_input(
                "Destination Account Pre-Transaction Balance (oldbalanceDest)",
                min_value=0.0,
                value=0.0,
                step=1000.0,
                format="%.2f",
            )
        submitted = st.form_submit_button("Evaluate Transaction Risk", type="primary")

    if submitted:
        raw_df = pd.DataFrame([{
            "type": tx_type,
            "amount": amount,
            "oldbalanceOrg": oldbalance_org,
            "oldbalanceDest": oldbalance_dest,
        }])
        model_df = prepare_pre_auth_features(raw_df)
        prob = float(model_pipeline.predict_proba(model_df)[:, 1][0])
        decision = "BLOCK (FRAUD)" if prob >= threshold else "APPROVE"

        result_df = model_df.copy()
        result_df["fraud_probability"] = prob
        result_df["decision"] = decision

        saved_count = log_predictions(result_df, threshold)
        st.success(f"Saved {saved_count} record to `{DB_PATH}`")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Decision", decision)
        m2.metric("Fraud Probability", f"{prob:.2%}")
        m3.metric("Projected Origin Balance", f"{model_df['newbalanceOrig'].iloc[0]:,.2f}")
        m4.metric("Projected Destination Balance", f"{model_df['newbalanceDest'].iloc[0]:,.2f}")

        if decision == "BLOCK (FRAUD)":
            st.error(f"🚨 Transaction blocked! Risk score ({prob:.2%}) exceeded threshold ({threshold:.2%}).")
        else:
            st.success(f"✅ Transaction approved. Risk score ({prob:.2%}) is below threshold ({threshold:.2%}).")

        st.markdown("#### 🔍 Feature Risk Contributions (Shapley Values)")
        shap_df = compute_shapley_contributions(model_pipeline, model_df)

        chart_col, table_col = st.columns([1.2, 1])
        with chart_col:
            fig = plot_shapley_bar(shap_df)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with table_col:
            st.dataframe(shap_df, use_container_width=True, hide_index=True)

with tab_batch:
    st.subheader("Batch CSV Transaction Scoring")
    st.caption("Upload a CSV containing `type`, `amount`, `oldbalanceOrg`, and `oldbalanceDest`.")
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:
        batch_raw = pd.read_csv(uploaded_file)
        required_cols = {"type", "amount", "oldbalanceOrg", "oldbalanceDest"}
        missing = required_cols - set(batch_raw.columns)

        if missing:
            st.error(f"Missing required columns: {', '.join(sorted(missing))}")
        else:
            batch_features = prepare_pre_auth_features(batch_raw)
            probs = model_pipeline.predict_proba(batch_features)[:, 1]
            decisions = np.where(probs >= threshold, "BLOCK (FRAUD)", "APPROVE")

            batch_scored = batch_features.copy()
            batch_scored["fraud_probability"] = probs
            batch_scored["decision"] = decisions

            saved_count = log_predictions(batch_scored, threshold)
            st.success(f"Scored and saved {saved_count:,} transactions to `{DB_PATH}`.")

            b1, b2, b3 = st.columns(3)
            b1.metric("Total Scored", f"{len(batch_scored):,}")
            b2.metric("Flagged Fraud", f"{(decisions == 'BLOCK (FRAUD)').sum():,}")
            b3.metric("Approved", f"{(decisions == 'APPROVE').sum():,}")

            st.dataframe(batch_scored, use_container_width=True, hide_index=True)
            st.download_button(
                label="⬇️ Download Scored Batch CSV",
                data=batch_scored.to_csv(index=False).encode("utf-8"),
                file_name=f"scored_transactions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )

with tab_logs:
    conn = sqlite3.connect(DB_PATH)
    try:
        total_rows = conn.execute("SELECT COUNT(*) FROM audit_logs").fetchone()[0]
        logs_df = pd.read_sql_query("SELECT * FROM audit_logs ORDER BY id DESC LIMIT 100", conn)
        full_logs_df = pd.read_sql_query("SELECT * FROM audit_logs ORDER BY id DESC", conn)
    finally:
        conn.close()

    col_hdr, col_refresh, col_export = st.columns([3.5, 1, 1.2])
    with col_hdr:
        st.subheader("Recent Production Audit Logs (SQLite)")
        st.caption(f"📁 Database file: `{DB_PATH}`")
    with col_refresh:
        st.button("🔄 Refresh Logs", use_container_width=True)
    with col_export:
        st.download_button(
            label="⬇️ Export CSV",
            data=full_logs_df.to_csv(index=False).encode("utf-8"),
            file_name=f"fraud_audit_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            disabled=full_logs_df.empty,
            use_container_width=True,
        )

    if logs_df.empty:
        st.info("No transactions scored yet. Score a transaction in Tab 1 or Tab 2 first.")
    else:
        st.caption(f"Showing latest {len(logs_df)} of **{total_rows:,}** total saved records.")
        st.dataframe(logs_df, use_container_width=True, hide_index=True)
