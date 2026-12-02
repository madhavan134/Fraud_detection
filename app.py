import os
import ssl
from datetime import datetime, timezone
import joblib
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text
from urllib.parse import urlparse
from sqlalchemy.engine import URL

# ---------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Real-Time Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Real-Time Financial Fraud Detection System")
st.markdown("Score incoming transactions using your trained ML pipeline and log results to a SQL database.")

# ---------------------------------------------------------
# 2. Load Trained Model Artifact (Cached)
# ---------------------------------------------------------
@st.cache_resource
def load_model_artifact(path="fraud_model.pkl"):
    return joblib.load(path)

try:
    artifact = load_model_artifact("fraud_model.pkl")
    pipeline = artifact["pipeline"]
    model_name = artifact["model_name"]
    threshold = float(artifact["optimal_threshold"])
    feature_cols = artifact["features"]
except Exception as e:
    st.error(f"Could not load 'fraud_model.pkl'. Error: {e}")
    st.stop()

# ---------------------------------------------------------
# 3. Database Connection & Table Initialization (Pure-Python pg8000)
# ---------------------------------------------------------
# ---------------------------------------------------------
# 3. Database Connection & Table Initialization (Safe & Crash-Proof)
# ---------------------------------------------------------
@st.cache_resource
def get_db_engine():
    raw_url = ""
    try:
        raw_url = st.secrets["DATABASE_URL"].strip()
    except Exception:
        raw_url = os.environ.get("DATABASE_URL", "").strip()

    # Clean up if user pasted full `psql 'postgresql://...'` command
    if raw_url.startswith("psql "):
        raw_url = raw_url[5:].strip()
    raw_url = raw_url.strip("'\"")

    if not raw_url:
        return create_engine("sqlite:///fraud_logs.db", pool_pre_ping=True)

    # Normalize scheme so urlparse extracts host/user/pass/port/db cleanly
    normalized = raw_url
    for prefix in ("postgresql+pg8000://", "postgresql+psycopg2://", "postgresql+psycopg://", "postgres://"):
        if normalized.startswith(prefix):
            normalized = "postgresql://" + normalized[len(prefix):]
            break

    # Handle passwords with unencoded '@' by splitting on the LAST '@' before the host
    try:
        scheme_rest = normalized.split("://", 1)[1]
        creds, host_db = scheme_rest.rsplit("@", 1)
        username, password = creds.split(":", 1)
        parsed = urlparse("postgresql://placeholder@" + host_db)

        db_object = URL.create(
            drivername="postgresql+pg8000",
            username=username,
            password=password,
            host=parsed.hostname,
            port=parsed.port or 5432,
            database=parsed.path.lstrip("/") or "postgres",
        )
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE

        return create_engine(db_object, connect_args={"ssl_context": ssl_context}, pool_pre_ping=True)
    except Exception:
        return create_engine("sqlite:///fraud_logs.db", pool_pre_ping=True)

engine = get_db_engine()

def init_db(db_engine):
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
    if db_engine.url.drivername == "sqlite":
        create_table_sql = create_table_sql.replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")

    with db_engine.begin() as conn:
        conn.execute(text(create_table_sql))

try:
    init_db(engine)
except Exception as conn_err:
    st.warning(f"⚠️ Cloud PostgreSQL unreachable ({type(conn_err).__name__}: check host/pooler in Secrets). Using SQLite fallback.")
    engine = create_engine("sqlite:///fraud_logs.db", pool_pre_ping=True)
    init_db(engine)


def save_prediction_to_sql(record: dict):
    insert_sql = text("""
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
    with engine.begin() as conn:
        conn.execute(insert_sql, record)

def fetch_recent_logs(limit=50):
    query = text(f"SELECT * FROM transaction_logs ORDER BY id DESC LIMIT {int(limit)}")
    with engine.connect() as conn:
        return pd.read_sql(query, conn)

# ---------------------------------------------------------
# 4. Sidebar: Model Metadata & Threshold Override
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
        help="Transactions with fraud probability >= threshold are flagged as FRAUD."
    )
    db_type = "Local SQLite (fraud_logs.db)" if engine.url.drivername == "sqlite" else "Cloud PostgreSQL (pg8000)"
    st.caption(f"🗄️ **Database:** {db_type}")

# ---------------------------------------------------------
# 5. Real-Time Transaction Scoring Form
# ---------------------------------------------------------
st.subheader("1️⃣ Enter Incoming Transaction Details")

with st.form("txn_form", clear_on_submit=False):
    col1, col2, col3 = st.columns(3)

    with col1:
        txn_type = st.selectbox(
            "Transaction Type",
            options=["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
            index=0
        )
        hour = st.number_input("Hour of Day (0–23)", min_value=0, max_value=23, value=14, step=1)
        amount = st.number_input("Transaction Amount", min_value=0.01, value=150000.0, step=1000.0, format="%.2f")

    with col2:
        oldbalance_org = st.number_input("Sender Old Balance", min_value=0.0, value=150000.0, step=1000.0, format="%.2f")
        newbalance_orig = st.number_input("Sender New Balance", min_value=0.0, value=0.0, step=1000.0, format="%.2f")

    with col3:
        oldbalance_dest = st.number_input("Recipient Old Balance", min_value=0.0, value=0.0, step=1000.0, format="%.2f")
        newbalance_dest = st.number_input("Recipient New Balance", min_value=0.0, value=0.0, step=1000.0, format="%.2f")

    submitted = st.form_submit_button("🔍 Score & Save Transaction", type="primary", use_container_width=True)

if submitted:
    input_df = pd.DataFrame([{
        "type": txn_type,
        "hour": int(hour),
        "amount": float(amount),
        "oldbalanceOrg": float(oldbalance_org),
        "newbalanceOrig": float(newbalance_orig),
        "oldbalanceDest": float(oldbalance_dest),
        "newbalanceDest": float(newbalance_dest),
    }])[feature_cols]

    fraud_prob = float(pipeline.predict_proba(input_df)[:, 1])
    is_fraud = fraud_prob >= active_threshold
    pred_label = "FRAUD" if is_fraud else "LEGIT"

    st.divider()
    res_col1, res_col2, res_col3 = st.columns(3)
    res_col1.metric("Fraud Probability", f"{fraud_prob:.2%}")
    res_col2.metric("Decision Cutoff", f"{active_threshold:.2%}")
    res_col3.metric("Status", "🚨 BLOCKED (FRAUD)" if is_fraud else "✅ APPROVED (LEGIT)")

    if is_fraud:
        st.error(f"**High Risk Alert:** Fraud probability ({fraud_prob:.2%}) exceeds cutoff ({active_threshold:.2%}). Transaction blocked.")
    else:
        st.success(f"**Transaction Approved:** Fraud probability ({fraud_prob:.2%}) is below cutoff ({active_threshold:.2%}).")

    log_record = {
        "created_at": datetime.now(timezone.utc).replace(tzinfo=None),
        "txn_type": txn_type,
        "hour": int(hour),
        "amount": float(amount),
        "oldbalance_org": float(oldbalance_org),
        "newbalance_orig": float(newbalance_orig),
        "oldbalance_dest": float(oldbalance_dest),
        "newbalance_dest": float(newbalance_dest),
        "fraud_probability": round(fraud_prob, 6),
        "threshold_used": round(active_threshold, 4),
        "prediction": pred_label,
        "model_name": model_name,
    }
    try:
        save_prediction_to_sql(log_record)
        st.toast("Saved transaction details to SQL database!", icon="💾")
    except Exception as db_err:
        st.warning(f"Prediction completed, but database insert failed: {db_err}")

# ---------------------------------------------------------
# 6. Live SQL Audit Log Table
# ---------------------------------------------------------
st.divider()
st.subheader("2️⃣ Live SQL Transaction Audit Log")

try:
    logs_df = fetch_recent_logs(limit=50)
    if logs_df.empty:
        st.info("No transactions logged yet. Submit a transaction above to see it stored in SQL.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Logged Transactions (Last 50)", len(logs_df))
        k2.metric("Flagged Frauds", int((logs_df["prediction"] == "FRAUD").sum()))
        k3.metric("Blocked Fraud Value", f"{logs_df.loc[logs_df['prediction'] == 'FRAUD', 'amount'].sum():,.2f}")

        st.dataframe(logs_df, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇️ Download SQL Logs as CSV",
            data=logs_df.to_csv(index=False).encode("utf-8"),
            file_name="fraud_audit_logs.csv",
            mime="text/csv",
        )
except Exception as e:
    st.error(f"Could not read from SQL database: {e}")
