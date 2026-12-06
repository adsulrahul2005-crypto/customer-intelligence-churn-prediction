
import pandas as pd

# Load Dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# 1. Total Customers
print("Total Customers:", len(df))

# 2. Churn Distribution
print("\n--- CHURN DISTRIBUTION ---")
print(df["Churn"].value_counts())

# 3. Churn Percentage
print("\n--- CHURN PERCENTAGE ---")
print(df["Churn"].value_counts(normalize=True) * 100)

# 4. Gender Analysis
print("\n--- GENDER ANALYSIS ---")
print(df["gender"].value_counts())

# 5. Contract Analysis
print("\n--- CONTRACT ANALYSIS ---")
print(df["Contract"].value_counts())

# 6. Average Monthly Charges
print("\n--- AVERAGE MONTHLY CHARGES ---")
print(df["MonthlyCharges"].mean())

# 7. Average Tenure
print("\n--- AVERAGE TENURE ---")
print(df["tenure"].mean())

# 8. Churn by Contract
print("\n--- CHURN BY CONTRACT ---")
print(pd.crosstab(df["Contract"], df["Churn"]))
