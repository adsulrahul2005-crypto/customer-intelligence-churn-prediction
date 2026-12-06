
import pandas as pd
import os

# Load Dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Original Shape:", df.shape)

# 1. Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# 2. Check Duplicates
print("\nDuplicates:", df.duplicated().sum())

# 3. Convert TotalCharges into Numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# 4. Handle Missing Values
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# 5. Remove Duplicate Rows
df = df.drop_duplicates()

# 6. Remove Unnecessary Spaces from Column Names
df.columns = df.columns.str.strip()

# 7. Final Check
print("\nCleaned Shape:", df.shape)
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# 8. Save Cleaned Dataset
os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/cleaned_customer_data.csv",
    index=False
)

print("\nCleaned Dataset Saved Successfully!")
