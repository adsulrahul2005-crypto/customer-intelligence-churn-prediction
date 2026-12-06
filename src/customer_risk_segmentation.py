
import pandas as pd
import joblib

# Load cleaned customer data
df = pd.read_csv(
    "data/processed/cleaned_customer_data.csv"
)

# Load new churn pipeline
model = joblib.load(
    "models/churn_pipeline.pkl"
)

# Prepare customer features
X = df.drop(
    columns=["customerID", "Churn"]
)

# Predict churn probability
probabilities = model.predict_proba(X)[:, 1]

# Add churn probability
df["Churn_Probability"] = probabilities

# Assign risk category
def assign_risk(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.60:
        return "Medium Risk"

    else:
        return "High Risk"


df["Risk_Level"] = df["Churn_Probability"].apply(
    assign_risk
)

# Save updated risk data
df.to_csv(
    "data/processed/customer_risk_data.csv",
    index=False
)

print("\n========== CUSTOMER RISK SEGMENTATION ==========")

print("\nRisk Category Counts:")
print(df["Risk_Level"].value_counts())

print("\nAverage Churn Probability:")
print(round(df["Churn_Probability"].mean(), 4))

print("\nCustomer Risk Data Updated Successfully!")
