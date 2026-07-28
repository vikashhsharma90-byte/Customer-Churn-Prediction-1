import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("models/churn_model.pkl")
columns = joblib.load("models/columns.pkl")

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("📊 Customer Churn Prediction")
st.write("Enter customer details below and click Predict.")

# =======================
# User Inputs
# =======================

gender = st.selectbox("Gender", ["Female", "Male"])

SeniorCitizen = st.selectbox(
    "Senior Citizen",
    [0, 1]
)

Partner = st.selectbox(
    "Partner",
    ["No", "Yes"]
)

Dependents = st.selectbox(
    "Dependents",
    ["No", "Yes"]
)

tenure = st.number_input(
    "Tenure (Months)",
    min_value=0,
    max_value=72,
    value=12
)

PhoneService = st.selectbox(
    "Phone Service",
    ["No", "Yes"]
)

MultipleLines = st.selectbox(
    "Multiple Lines",
    ["No", "Yes", "No phone service"]
)

InternetService = st.selectbox(
    "Internet Service",
    ["DSL", "Fiber optic", "No"]
)

OnlineSecurity = st.selectbox(
    "Online Security",
    ["No", "Yes", "No internet service"]
)

OnlineBackup = st.selectbox(
    "Online Backup",
    ["No", "Yes", "No internet service"]
)

DeviceProtection = st.selectbox(
    "Device Protection",
    ["No", "Yes", "No internet service"]
)

TechSupport = st.selectbox(
    "Tech Support",
    ["No", "Yes", "No internet service"]
)

StreamingTV = st.selectbox(
    "Streaming TV",
    ["No", "Yes", "No internet service"]
)

StreamingMovies = st.selectbox(
    "Streaming Movies",
    ["No", "Yes", "No internet service"]
)

Contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

PaperlessBilling = st.selectbox(
    "Paperless Billing",
    ["No", "Yes"]
)

PaymentMethod = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

MonthlyCharges = st.number_input(
    "Monthly Charges",
    min_value=0.0,
    value=70.0
)

TotalCharges = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=1000.0
)

# =======================
# Prediction
# =======================

if st.button("Predict Churn"):

    sample = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [SeniorCitizen],
        "Partner": [Partner],
        "Dependents": [Dependents],
        "tenure": [tenure],
        "PhoneService": [PhoneService],
        "MultipleLines": [MultipleLines],
        "InternetService": [InternetService],
        "OnlineSecurity": [OnlineSecurity],
        "OnlineBackup": [OnlineBackup],
        "DeviceProtection": [DeviceProtection],
        "TechSupport": [TechSupport],
        "StreamingTV": [StreamingTV],
        "StreamingMovies": [StreamingMovies],
        "Contract": [Contract],
        "PaperlessBilling": [PaperlessBilling],
        "PaymentMethod": [PaymentMethod],
        "MonthlyCharges": [MonthlyCharges],
        "TotalCharges": [TotalCharges]
    })

    # Manual encoding
    sample["gender"] = sample["gender"].map({"Female": 0, "Male": 1})
    sample["Partner"] = sample["Partner"].map({"No": 0, "Yes": 1})
    sample["Dependents"] = sample["Dependents"].map({"No": 0, "Yes": 1})
    sample["PhoneService"] = sample["PhoneService"].map({"No": 0, "Yes": 1})
    sample["PaperlessBilling"] = sample["PaperlessBilling"].map({"No": 0, "Yes": 1})

    sample["MultipleLines"] = sample["MultipleLines"].map({
        "No": 0,
        "Yes": 1,
        "No phone service": 2
    })

    sample["InternetService"] = sample["InternetService"].map({
        "DSL": 0,
        "Fiber optic": 1,
        "No": 2
    })

    yes_no = {
        "No": 0,
        "Yes": 1,
        "No internet service": 2
    }

    for col in [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]:
        sample[col] = sample[col].map(yes_no)

    sample["Contract"] = sample["Contract"].map({
        "Month-to-month": 0,
        "One year": 1,
        "Two year": 2
    })

    sample["PaymentMethod"] = sample["PaymentMethod"].map({
        "Electronic check": 0,
        "Mailed check": 1,
        "Bank transfer (automatic)": 2,
        "Credit card (automatic)": 3
    })

    # Arrange columns exactly as training data
    sample = sample[columns]

    # Prediction
    prediction = model.predict(sample)
    probability = model.predict_proba(sample)

    if prediction[0] == 1:
        st.error("⚠️ Customer is likely to churn.")
    else:
        st.success("✅ Customer is likely to stay.")

    st.subheader("Prediction Probability")
    st.write(f"Stay: **{probability[0][0] * 100:.2f}%**")
    st.write(f"Churn: **{probability[0][1] * 100:.2f}%**")