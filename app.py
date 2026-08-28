import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# Load Model
# -----------------------------

model = joblib.load("upi_fraud_model.pkl")

# -----------------------------
# Page
# -----------------------------

st.set_page_config(
    page_title="UPI Fraud Detection",
    page_icon="🛡️"
)

st.title("🛡️ UPI Fraud Detection System")
st.write("Machine-learning based transaction risk assessment")

st.divider()

# -----------------------------
# Transaction Inputs
# -----------------------------

amount = st.number_input(
    "Transaction Amount (₹)",
    min_value=1.0,
    value=500.0
)

transaction_hour = st.slider(
    "Transaction Hour",
    0,
    23,
    14
)

sender_age = st.number_input(
    "Sender Age",
    min_value=18,
    max_value=100,
    value=25
)

receiver_age = st.number_input(
    "Receiver Age",
    min_value=18,
    max_value=100,
    value=30
)

account_age_days = st.number_input(
    "Account Age (days)",
    min_value=1,
    max_value=5000,
    value=1000
)

device_changed = st.selectbox(
    "New Device?",
    ["No", "Yes"]
)

location_changed = st.selectbox(
    "Location Changed?",
    ["No", "Yes"]
)

failed_attempts = st.number_input(
    "Failed Attempts",
    min_value=0,
    max_value=20,
    value=0
)

transactions_last_10min = st.number_input(
    "Transactions in Last 10 Minutes",
    min_value=0,
    max_value=50,
    value=1
)

avg_transaction_amount = st.number_input(
    "Average Transaction Amount (₹)",
    min_value=1.0,
    max_value=100000.0,
    value=500.0
)

# -----------------------------
# Calculated Features
# -----------------------------

amount_ratio = amount / avg_transaction_amount

new_account = int(account_age_days < 30)

# -----------------------------
# Button
# -----------------------------

if st.button("🔍 CHECK TRANSACTION"):

    # Create transaction
    transaction = pd.DataFrame([{
        "amount": amount,
        "transaction_hour": transaction_hour,
        "sender_age": sender_age,
        "receiver_age": receiver_age,
        "account_age_days": account_age_days,
        "device_changed": int(device_changed == "Yes"),
        "location_changed": int(location_changed == "Yes"),
        "failed_attempts": failed_attempts,
        "transactions_last_10min": transactions_last_10min,
        "avg_transaction_amount": avg_transaction_amount,
        "amount_ratio": amount_ratio,
        "new_account": new_account
    }])

    # -----------------------------
    # Prediction
    # -----------------------------

    probability = model.predict_proba(transaction)[0][1]

    # -----------------------------
    # Risk Level
    # -----------------------------

    if probability >= 0.40:
        risk_level = "HIGH"
        decision = "BLOCK / MANUAL REVIEW"

    elif probability >= 0.20:
        risk_level = "MEDIUM"
        decision = "ADDITIONAL VERIFICATION"

    else:
        risk_level = "LOW"
        decision = "APPROVE"

    # -----------------------------
    # Display Probability
    # -----------------------------

    st.divider()

    st.subheader("Fraud Risk")

    st.metric(
        "Fraud Probability",
        f"{probability * 100:.2f}%"
    )

    # -----------------------------
    # Display Risk
    # -----------------------------

    st.subheader("Risk Level")

    if risk_level == "HIGH":
        st.error("🔴 HIGH RISK")

    elif risk_level == "MEDIUM":
        st.warning("🟠 MEDIUM RISK")

    else:
        st.success("🟢 LOW RISK")

    # -----------------------------
    # Display Decision
    # -----------------------------

    st.subheader("Transaction Decision")

    if decision == "BLOCK / MANUAL REVIEW":
        st.error("🚫 " + decision)

    elif decision == "ADDITIONAL VERIFICATION":
        st.warning("⚠️ " + decision)

    else:
        st.success("✅ " + decision)

    # -----------------------------
    # Risk Factors
    # -----------------------------

    risk_factors = []

    if device_changed == "Yes":
        risk_factors.append("New device detected")

    if location_changed == "Yes":
        risk_factors.append("Location changed")

    if failed_attempts >= 3:
        risk_factors.append("Multiple failed attempts")

    if transactions_last_10min >= 5:
        risk_factors.append("High transaction frequency")

    if amount_ratio >= 5:
        risk_factors.append("Transaction amount is unusually high")

    if transaction_hour <= 4 or transaction_hour >= 23:
        risk_factors.append("Transaction occurred at an unusual hour")

    if account_age_days < 30:
        risk_factors.append("Very new account")

    # -----------------------------
    # Display Risk Factors
    # -----------------------------

    st.subheader("⚠️ Risk Factors")

    if risk_factors:

        for factor in risk_factors:
            st.write("• " + factor)

    else:

        st.write("No major suspicious factors detected.")