import os
import ssl
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text

st.set_page_config(
    page_title="Real-Time Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Real-Time Financial Fraud Detection System")
st.markdown(
    "Score single or batch transactions using your trained ML pipeline and log results to a SQL database."
)

TXN_TYPES = ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"]
SCORED_TYPES = ["TRANSFER", "CASH_OUT"]  # other types are treated as 0% fraud risk
BATCH_REQUIRED_COLS = [
    "type", "hour", "amount", "oldbalanceOrg",
    "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
]


# ---------------------------------------------------------
# 1. Load the model
# ---------------------------------------------------------
@st.cache_resource
def load_model_artifact(path="fraud_model.pkl"):
    return joblib.load(path)


try:
    artifact = load_model_artifact("fraud_model.pkl")
    pipeline = artifact["pipeline"]
    model_name = artifact["model_name"]
    threshold = float(artifact["optimal_threshold"])
    feature_cols = list(artifact["features"])
except Exception as e:
    st.error(f"Could not load 'fraud_model.pkl'. Error: {e}")
    st.stop()


# ---------------------------------------------------------
# 2. Database connection
# ---------------------------------------------------------
@st.cache_resource
def get_db_engine():
    try:
        db_url = st.secrets["DATABASE_URL"]
    except Exception:
        db_url = os.environ.get("DATABASE_URL", "sqlite:///fraud_logs.db")

    if db_url.startswith("postgres://"):
        db_url = db_url.replace("postgres://", "postgresql+pg8000://", 1)
    elif db_url.startswith("postgresql://"):
        db_url = db_url.replace("postgresql://", "postgresql+pg8000://", 1)
    elif "+psycopg2" in db_url:
        db_url = db_url.replace("+psycopg2", "+pg8000", 1)
    elif "+psycopg" in db_url:
        db_url = db_url.replace("+psycopg", "+pg8000", 1)

    connect_args = {}
    if "pg8000" in db_url and "?" in db_url:
        db_url = db_url.split("?")[0]
        # Note: this skips certificate verification, as in your original code.
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        connect_args["ssl_context"] = ssl_context

    return create_engine(db_url, connect_args=connect_args, pool_pre_ping=True)


engine = get_db_engine()


def init_db():
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS transaction_logs (
        id SERIAL PRIMARY KEY,
        created_at TIMESTAMP NOT NULL,
        txn_type VARCHAR(20) NOT NULL,
        hour INT NOT NULL,
        amount DOUBLE PRECISION NOT NULL,
        oldbalance_org DOUBLE PRECISION NOT NULL,
        newbalance_orig DOUBLE PRECISION NOT NULL,
        oldbalance_dest DOUBLE PRECISION NOT NULL,
        newbalance_dest DOUBLE PRECISION NOT NULL,
        fraud_probability DOUBLE PRECISION NOT NULL,
        threshold_used DOUBLE PRECISION NOT NULL,
        prediction VARCHAR(20) NOT NULL,
        model_name VARCHAR(50) NOT NULL
    );
    """
    if engine.url.drivername == "sqlite":
        create_table_sql = create_table_sql.replace(
            "SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT"
        )
    with engine.begin() as conn:
        conn.execute(text(create_table_sql))


init_db()

INSERT_SQL = text("""
    INSERT INTO transaction_logs (
        created_at, txn_type, hour, amount, oldbalance_org,
        newbalance_orig, oldbalance_dest, newbalance_dest,
        fraud_probability, threshold_used, prediction, model_name
    ) VALUES (
        :created_at, :txn_type, :hour, :amount, :oldbalance_org,
        :newbalance_orig, :oldbalance_dest, :newbalance_dest,
        :fraud_probability, :threshold_used, :prediction, :model_name
    )
""")


def save_records_to_sql(records: list[dict]):
    if not records:
        return
    with engine.begin() as conn:
        conn.execute(INSERT_SQL, records)


def fetch_recent_logs(limit=50):
    query = text(f"SELECT * FROM transaction_logs ORDER BY id DESC LIMIT {int(limit)}")
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


# ---------------------------------------------------------
# 3. Feature engineering and scoring helpers
# ---------------------------------------------------------
def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transaction columns into the features the model was trained on."""
    feats = pd.DataFrame(index=raw.index)
    feats["type"] = raw["type"].astype(str)
    feats["hour"] = raw["hour"].astype(int)
    feats["amount"] = raw["amount"].astype(float)
    feats["oldbalanceOrg"] = raw["oldbalanceOrg"].astype(float)
    feats["newbalanceOrig"] = raw["newbalanceOrig"].astype(float)
    feats["oldbalanceDest"] = raw["oldbalanceDest"].astype(float)
    feats["newbalanceDest"] = raw["newbalanceDest"].astype(float)
    feats["errorBalanceOrig"] = feats["newbalanceOrig"] + feats["amount"] - feats["oldbalanceOrg"]
    feats["errorBalanceDest"] = feats["oldbalanceDest"] + feats["amount"] - feats["newbalanceDest"]
    feats["is_emptied"] = (
        (feats["oldbalanceOrg"] > 0) & (feats["newbalanceOrig"] == 0)
    ).astype(int)
    return feats


def predict_fraud_probability(feats: pd.DataFrame) -> np.ndarray:
    """Return fraud probability per row. Non-scored transaction types get 0.0."""
    probs = np.zeros(len(feats), dtype=float)
    mask = feats["type"].isin(SCORED_TYPES).to_numpy()
    if mask.any():
        X = feats.loc[mask, feature_cols]
        probs[mask] = pipeline.predict_proba(X)[:, 1]
    return probs


def make_log_records(feats: pd.DataFrame, probs: np.ndarray, cutoff: float) -> list[dict]:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    records = []
    for (_, row), p in zip(feats.iterrows(), probs):
        p = float(p)
        records.append({
            "created_at": now,
            "txn_type": str(row["type"]),
            "hour": int(row["hour"]),
            "amount": float(row["amount"]),
            "oldbalance_org": float(row["oldbalanceOrg"]),
            "newbalance_orig": float(row["newbalanceOrig"]),
            "oldbalance_dest": float(row["oldbalanceDest"]),
            "newbalance_dest": float(row["newbalanceDest"]),
            "fraud_probability": p,
            "threshold_used": float(cutoff),
            "prediction": "FRAUD" if p >= cutoff else "LEGIT",
            "model_name": model_name,
        })
    return records


# ---------------------------------------------------------
# 4. Sidebar: model configuration
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Model Configuration")
    st.info(f"**Active Model:** {model_name}\n\n**Saved Cutoff:** `{threshold:.2f}`")

    active_threshold = st.slider(
        "Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=threshold,
        step=0.05,
        help="Transactions with fraud probability >= threshold are flagged as FRAUD.",
    )

    if st.button("💾 Save Cutoff as Default", use_container_width=True):
        try:
            artifact["optimal_threshold"] = round(float(active_threshold), 4)
            joblib.dump(artifact, "fraud_model.pkl")
            load_model_artifact.clear()
            st.success(f"Saved `{active_threshold:.2f}` to `fraud_model.pkl`!")
            st.rerun()
        except Exception as save_err:
            st.error(f"Failed to update cutoff: {save_err}")

    db_type = (
        "Local SQLite (fraud_logs.db)"
        if engine.url.drivername == "sqlite"
        else "Cloud PostgreSQL (pg8000)"
    )
    st.caption(f"🗄️ **Database:** {db_type}")
    st.caption(f"🧬 **Features Loaded ({len(feature_cols)}):** {', '.join(feature_cols)}")


# ---------------------------------------------------------
# 5. Scoring interface: single vs. batch CSV upload
# ---------------------------------------------------------
tab_single, tab_batch = st.tabs(
    ["1️⃣ Single Transaction Scoring", "📂 Batch CSV Upload Scoring"]
)

# --- TAB 1: SINGLE TRANSACTION ---
with tab_single:
    st.subheader("Enter Incoming Transaction Details")

    with st.form("txn_form", clear_on_submit=False):
        col1, col2, col3 = st.columns(3)

        with col1:
            txn_type = st.selectbox("Transaction Type", options=TXN_TYPES, index=0)
            hour = st.number_input("Hour of Day (0–23)", min_value=0, max_value=23, value=14, step=1)
            amount = st.number_input(
                "Transaction Amount", min_value=0.01, value=150000.0, step=1000.0, format="%.2f"
            )

        with col2:
            oldbalance_org = st.number_input(
                "Sender Old Balance", min_value=0.0, value=150000.0, step=1000.0, format="%.2f"
            )
            newbalance_orig = st.number_input(
                "Sender New Balance", min_value=0.0, value=0.0, step=1000.0, format="%.2f"
            )

        with col3:
            oldbalance_dest = st.number_input(
                "Recipient Old Balance", min_value=0.0, value=0.0, step=1000.0, format="%.2f"
            )
            newbalance_dest = st.number_input(
                "Recipient New Balance", min_value=0.0, value=0.0, step=1000.0, format="%.2f"
            )

        submitted = st.form_submit_button(
            "🔍 Score & Save Transaction", type="primary", use_container_width=True
        )

    if submitted:
        raw_row = pd.DataFrame([{
            "type": txn_type,
            "hour": int(hour),
            "amount": float(amount),
            "oldbalanceOrg": float(oldbalance_org),
            "newbalanceOrig": float(newbalance_orig),
            "oldbalanceDest": float(oldbalance_dest),
            "newbalanceDest": float(newbalance_dest),
        }])
        feats = build_features(raw_row)
        fraud_prob = float(predict_fraud_probability(feats)[0])
        error_orig = float(feats["errorBalanceOrig"].iloc[0])
        error_dest = float(feats["errorBalanceDest"].iloc[0])
        is_emptied = int(feats["is_emptied"].iloc[0])

        is_fraud = fraud_prob >= active_threshold

        st.divider()
        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric("Fraud Probability", f"{fraud_prob:.2%}")
        res_col2.metric("Decision Cutoff", f"{active_threshold:.2%}")
        res_col3.metric(
            "Status", "🚨 BLOCKED (FRAUD)" if is_fraud else "✅ APPROVED (LEGIT)"
        )

        with st.expander("📊 View Computed Balance Diagnostics"):
            d1, d2, d3 = st.columns(3)
            d1.metric("Sender Balance Error", f"{error_orig:,.2f}")
            d2.metric("Recipient Balance Error", f"{error_dest:,.2f}")
            d3.metric("Account Emptied?", "Yes (1)" if is_emptied == 1 else "No (0)")

        if is_fraud:
            st.error(
                f"**High Risk Alert:** Fraud probability ({fraud_prob:.2%}) exceeds "
                f"cutoff ({active_threshold:.2%}). Transaction blocked."
            )
        elif txn_type not in SCORED_TYPES:
            st.success(
                f"**Transaction Approved:** `{txn_type}` transactions carry 0.00% historical fraud risk."
            )
        else:
            st.success(
                f"**Transaction Approved:** Fraud probability ({fraud_prob:.2%}) "
                f"is below cutoff ({active_threshold:.2%})."
            )

        records = make_log_records(feats, np.array([fraud_prob]), active_threshold)
        try:
            save_records_to_sql(records)
            st.caption("🗄️ Transaction logged to the database.")
        except Exception as db_err:
            st.warning(f"Scored, but could not save to the database: {db_err}")

# --- TAB 2: BATCH CSV ---
with tab_batch:
    st.subheader("Upload a CSV of Transactions")
    st.caption("Required columns: " + ", ".join(BATCH_REQUIRED_COLS))

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded is not None:
        try:
            batch_raw = pd.read_csv(uploaded)
        except Exception as read_err:
            st.error(f"Could not read the CSV: {read_err}")
            batch_raw = None

        if batch_raw is not None:
            missing = [c for c in BATCH_REQUIRED_COLS if c not in batch_raw.columns]
            if missing:
                st.error(f"Missing required column(s): {', '.join(missing)}")
            elif batch_raw[BATCH_REQUIRED_COLS].isna().any().any():
                st.error("The CSV contains empty values in the required columns. Please fix and re-upload.")
            else:
                st.write(f"Loaded **{len(batch_raw):,}** rows.")

                if st.button("🔍 Score Batch", type="primary"):
                    try:
                        batch_feats = build_features(batch_raw)
                        batch_probs = predict_fraud_probability(batch_feats)
                        st.session_state["batch_feats"] = batch_feats
                        st.session_state["batch_probs"] = batch_probs
                        st.session_state["batch_raw"] = batch_raw
                    except Exception as score_err:
                        st.error(f"Scoring failed: {score_err}")

                if "batch_probs" in st.session_state and len(st.session_state["batch_probs"]) == len(batch_raw):
                    feats = st.session_state["batch_feats"]
                    probs = st.session_state["batch_probs"]

                    results = st.session_state["batch_raw"].copy()
                    results["fraud_probability"] = probs
                    results["prediction"] = np.where(probs >= active_threshold, "FRAUD", "LEGIT")

                    n_fraud = int((results["prediction"] == "FRAUD").sum())
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Transactions Scored", f"{len(results):,}")
                    m2.metric("Flagged as FRAUD", f"{n_fraud:,}")
                    m3.metric("Flagged Rate", f"{n_fraud / len(results):.2%}")

                    st.dataframe(results, use_container_width=True)

                    c1, c2 = st.columns(2)
                    with c1:
                        st.download_button(
                            "⬇️ Download Results CSV",
                            data=results.to_csv(index=False).encode("utf-8"),
                            file_name="fraud_batch_results.csv",
                            mime="text/csv",
                            use_container_width=True,
                        )
                    with c2:
                        if st.button("🗄️ Save Batch to Database", use_container_width=True):
                            try:
                                batch_records = make_log_records(feats, probs, active_threshold)
                                save_records_to_sql(batch_records)
                                st.success(f"Saved {len(batch_records):,} records to the database.")
                            except Exception as db_err:
                                st.error(f"Could not save batch: {db_err}")

# ---------------------------------------------------------
# 6. Recent logs
# ---------------------------------------------------------
st.divider()
with st.expander("🗂️ Recent Logged Transactions (latest 50)"):
    try:
        st.dataframe(fetch_recent_logs(50), use_container_width=True)
    except Exception as log_err:
        st.warning(f"Could not load logs: {log_err}")
