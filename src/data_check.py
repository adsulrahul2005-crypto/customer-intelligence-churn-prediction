
import pandas as pd

# Load Dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# 1. Dataset Information
print("\n--- DATASET SHAPE ---")
print(df.shape)

# 2. First 5 Rows
print("\n--- FIRST 5 ROWS ---")
print(df.head())

# 3. Column Names
print("\n--- COLUMNS ---")
print(df.columns.tolist())

# 4. Dataset Information
print("\n--- DATA INFO ---")
df.info()

# 5. Missing Values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 6. Duplicate Values
print("\n--- DUPLICATES ---")
print(df.duplicated().sum())

# 7. Statistical Summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())
