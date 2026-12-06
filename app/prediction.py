
import streamlit as st
import pandas as pd
import joblib

st.title("🔮 Customer Churn Prediction")

# Load saved model
model = joblib.load("models/best_churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_names = joblib.load("models/feature_names.pkl")

st.write("Enter customer details below:")

tenure = st.number_input("Tenure (Months)", 0, 72, 12)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total_charges = st.number_input("Total Charges", 0.0, 10000.0, 840.0)

senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Has Partner?", [0, 1])
dependents = st.selectbox("Has Dependents?", [0, 1])
phone = st.selectbox("Phone Service?", [0, 1])
paperless = st.selectbox("Paperless Billing?", [0, 1])

if st.button("Predict Churn"):

    customer = {col: 0 for col in feature_names}

    values = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "PhoneService": phone,
        "PaperlessBilling": paperless
    }

    for col, value in values.items():
        if col in customer:
            customer[col] = value

    input_df = pd.DataFrame([customer])[feature_names]

    input_scaled = scaler.transform(input_df)

    prediction = model.predict(input_scaled)
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction[0] == 1:
        st.error("Customer is likely to Churn!")
    else:
        st.success("Customer is likely to Stay!")

    st.metric("Churn Probability", f"{probability * 100:.2f}%")
