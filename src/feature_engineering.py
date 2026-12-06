
import pandas as pd

# Load Cleaned Dataset
df = pd.read_csv("data/processed/cleaned_customer_data.csv")

print("Original Shape:", df.shape)

# 1. Remove Customer ID
df = df.drop(columns=["customerID"])

# 2. Convert Churn into Numerical Values
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# 3. Create New Feature: Tenure Group
df["TenureGroup"] = pd.cut(
    df["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["0-12 Months", "13-24 Months",
            "25-48 Months", "49-72 Months"]
)

# 4. Identify Categorical Columns
categorical_cols = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

# 5. Apply One-Hot Encoding
df = pd.get_dummies(
    df,
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

# 6. Check Final Dataset
print("\nFinal Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

# 7. Save Model Ready Dataset
df.to_csv(
    "data/processed/model_ready_data.csv",
    index=False
)

print("\nFeature Engineering Completed!")
