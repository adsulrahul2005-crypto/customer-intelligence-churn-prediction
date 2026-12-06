
import pandas as pd
import joblib

# Load model files
model = joblib.load("models/best_churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_names = joblib.load("models/feature_names.pkl")

# Load model-ready dataset
df = pd.read_csv("data/processed/model_ready_data.csv")

# Select one real customer record
X = df.drop("Churn", axis=1)
customer = X.iloc[[0]]

# Prediction
customer_scaled = scaler.transform(customer)
prediction = model.predict(customer_scaled)
probability = model.predict_proba(customer_scaled)[0][1]

print("\n--- CUSTOMER CHURN PREDICTION ---")

if prediction[0] == 1:
    print("Customer is likely to churn!")
else:
    print("Customer is likely to stay!")

print(f"Churn Probability: {probability * 100:.2f}%")
