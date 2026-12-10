from datetime import datetime
import os
import sqlite3
import joblib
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
DB_PATH = os.path.join(BASE_DIR, "fraud_audit_logs.db")


@st.cache_resource
def load_model_artifact(path: str = MODEL_PATH):
    loaded = joblib.load(path)
    if isinstance(loaded, dict):
        return loaded["pipeline"], float(loaded.get("threshold", 0.65))
    return loaded, 0.65


try:
    model_pipeline, default_threshold = load_model_artifact(MODEL_PATH)
except FileNotFoundError:
    st.error(f"Model file `{MODEL_PATH}` not found. Export it from your notebook first.")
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
        shap_vals = X_transformed[0] * classifier.coef_[0]
    else:
        shap_vals = classifier.feature_importances_ * np.sign(X_transformed[0])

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

# -----------------------------------------------------------------------------
# 4. SQLite Audit Logger (Auto-Migrates Old Schema)
# -----------------------------------------------------------------------------
EXPECTED_COLS = [
    "timestamp",
    "tx_type",
    "amount",
    "oldbalanceOrg",
    "oldbalanceDest",
    "projected_newbalanceOrig",
    "projected_newbalanceDest",
    "fraud_probability",
    "threshold",
    "decision",
]


def init_db():
    conn = sqlite3.connect(DB_PATH)
    try:
        # Check if an old incompatible audit_logs table exists and recreate it
        cur = conn.execute("PRAGMA table_info(audit_logs)")
        existing_cols = [row[1] for row in cur.fetchall()]
        if existing_cols and not set(EXPECTED_COLS).issubset(set(existing_cols)):
            conn.execute("DROP TABLE audit_logs")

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
        conn.commit()
    finally:
        conn.close()


def log_predictions(scored_df: pd.DataFrame, threshold: float):
    init_db()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    records = scored_df.assign(timestamp=now_str, threshold=float(threshold)).rename(
        columns={
            "type": "tx_type",
            "newbalanceOrig": "projected_newbalanceOrig",
            "newbalanceDest": "projected_newbalanceDest",
        }
    )[EXPECTED_COLS]

    conn = sqlite3.connect(DB_PATH)
    try:
        records.to_sql("audit_logs", conn, if_exists="append", index=False)
        conn.commit()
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
            oldbalance_org = st.number_input("Sender Pre-Transaction Balance (oldbalanceOrg)", min_value=0.0, value=250000.0, step=1000.0, format="%.2f")
            oldbalance_dest = st.number_input("Recipient Pre-Transaction Balance (oldbalanceDest)", min_value=0.0, value=0.0, step=1000.0, format="%.2f")
        submitted = st.form_submit_button("Evaluate Transaction Risk", type="primary")

    if submitted:
        raw_df = pd.DataFrame([{"type": tx_type, "amount": amount, "oldbalanceOrg": oldbalance_org, "oldbalanceDest": oldbalance_dest}])
        model_df = prepare_pre_auth_features(raw_df)
        prob = float(model_pipeline.predict_proba(model_df)[:, 1][0])
        decision = "BLOCK (FRAUD)" if prob >= threshold else "APPROVE"

        result_df = model_df.copy()
        result_df["fraud_probability"] = prob
        result_df["decision"] = decision
        log_predictions(result_df, threshold)
        st.success(f"Logged to `{DB_PATH}`")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Decision", decision)
        m2.metric("Fraud Probability", f"{prob:.2%}")
        m3.metric("Projected Sender Balance", f"{model_df['newbalanceOrig'].iloc[0]:,.2f}")
        m4.metric("Projected Recipient Balance", f"{model_df['newbalanceDest'].iloc[0]:,.2f}")

        if decision == "BLOCK (FRAUD)":
            st.error(f"🚨 Transaction blocked! Risk score ({prob:.2%}) exceeded threshold ({threshold:.2%}).")
        else:
            st.success(f"✅ Transaction approved. Risk score ({prob:.2%}) is below threshold ({threshold:.2%}).")

        st.subheader("🔍 Shapley Value Explanation")
        try:
            shap_df = compute_shapley_contributions(model_pipeline, model_df)
            c_chart, c_table = st.columns([1.2, 1.0])
            with c_chart:
                st.bar_chart(shap_df.set_index("Feature")["Shapley Value (Log-Odds)"])
            with c_table:
                st.dataframe(shap_df.style.format({"Shapley Value (Log-Odds)": "{:+.4f}"}), use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"Could not compute Shapley breakdown: {e}")

with tab_batch:
    st.subheader("Batch Pre-Authorization CSV Scoring")
    uploaded_file = st.file_uploader("Upload Transactions CSV (`type`, `amount`, `oldbalanceOrg`, `oldbalanceDest`)", type=["csv"])
    if uploaded_file is not None:
        batch_raw = pd.read_csv(uploaded_file)
        required_cols = {"type", "amount", "oldbalanceOrg", "oldbalanceDest"}
        if not required_cols.issubset(batch_raw.columns):
            st.error(f"Missing required columns: {sorted(required_cols - set(batch_raw.columns))}")
        else:
            batch_prepared = prepare_pre_auth_features(batch_raw)
            probs = model_pipeline.predict_proba(batch_prepared)[:, 1]
            scored_batch = batch_prepared.copy()
            scored_batch["fraud_probability"] = probs
            scored_batch["decision"] = np.where(probs >= threshold, "BLOCK (FRAUD)", "APPROVE")
            log_predictions(scored_batch, threshold)
            st.success(f"Logged {len(scored_batch):,} rows to `{DB_PATH}`")

            c1, c2, c3 = st.columns(3)
            c1.metric("Transactions Scored", f"{len(scored_batch):,}")
            c2.metric("Blocked Transactions", f"{(scored_batch['decision'] == 'BLOCK (FRAUD)').sum():,}")
            c3.metric("Blocked Fraud Value", f"{scored_batch.loc[scored_batch['decision'] == 'BLOCK (FRAUD)', 'amount'].sum():,.2f}")

            st.dataframe(scored_batch, use_container_width=True)
            st.download_button("⬇️ Download Scored Results CSV", scored_batch.to_csv(index=False).encode("utf-8"), "scored_pre_auth_transactions.csv", "text/csv")

with tab_logs:
    col_hdr, col_btn = st.columns([4, 1])
    with col_hdr:
        st.subheader("Recent Production Audit Logs (SQLite)")
    with col_btn:
        st.button("🔄 Refresh Logs")

    conn = sqlite3.connect(DB_PATH)
    try:
        logs_df = pd.read_sql_query("SELECT * FROM audit_logs ORDER BY id DESC LIMIT 100", conn)
    finally:
        conn.close()

    if logs_df.empty:
        st.info("No transactions scored yet. Score a transaction in Tab 1 or Tab 2 first.")
    else:
        st.dataframe(logs_df, use_container_width=True, hide_index=True)





