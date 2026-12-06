
import pandas as pd
import joblib

# Load Complete Pipeline
model = joblib.load("models/churn_pipeline.pkl")

# Create New Customer
customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.50,
    "TotalCharges": 1026.00
}

# Convert into DataFrame
customer_df = pd.DataFrame([customer])

# Predict Churn
prediction = model.predict(customer_df)[0]

# Get Churn Probability
probability = model.predict_proba(customer_df)[0][1]

# Display Result
print("\n========== CUSTOMER CHURN PREDICTION ==========")

if prediction == 1:
    print("Customer may leave the company!")
else:
    print("Customer is likely to stay!")

print("Churn Probability:", round(probability * 100, 2), "%")
