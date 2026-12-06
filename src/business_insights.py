
import pandas as pd
import joblib

# Load Data
df = pd.read_csv(
    "data/processed/cleaned_customer_data.csv"
)

# Load Churn Risk Data
risk_df = pd.read_csv(
    "data/processed/customer_risk_data.csv"
)

print("\n========== CUSTOMER BUSINESS INSIGHTS ==========")

# 1. Churn Analysis by Contract
print("\n1. CHURN BY CONTRACT")

contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

print(contract_churn.round(2))

# 2. Churn Analysis by Internet Service
print("\n2. CHURN BY INTERNET SERVICE")

internet_churn = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

print(internet_churn.round(2))

# 3. Revenue at Risk
print("\n3. REVENUE AT RISK")

high_risk = risk_df[
    risk_df["Risk_Level"] == "High Risk"
]

revenue_at_risk = high_risk["MonthlyCharges"].sum()

print(
    "High Risk Customers:",
    len(high_risk)
)

print(
    "Monthly Revenue at Risk: $",
    round(revenue_at_risk, 2)
)

# 4. Average Charges of Churned Customers
print("\n4. CHURNED CUSTOMER CHARGES")

churned_customers = df[
    df["Churn"] == "Yes"
]

avg_charges = churned_customers[
    "MonthlyCharges"
].mean()

print(
    "Average Monthly Charges:",
    round(avg_charges, 2)
)

# 5. Customer Retention Suggestions
print("\n5. RETENTION SUGGESTIONS")

print("""
1. Offer discounts to high-risk customers.
2. Encourage month-to-month customers to choose longer contracts.
3. Provide better technical support.
4. Contact customers with high monthly charges.
5. Improve customer service experience.
""")

# 6. Save Business Insights
contract_churn.to_csv(
    "models/contract_churn_insights.csv"
)

internet_churn.to_csv(
    "models/internet_churn_insights.csv"
)

print("\nBusiness Insights Analysis Completed!")
