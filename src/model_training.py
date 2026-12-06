
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# 1. Load Cleaned Dataset
df = pd.read_csv("data/processed/cleaned_customer_data.csv")

print("Dataset Shape:", df.shape)

# 2. Separate Features and Target
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# 3. Identify Numerical and Categorical Columns
numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

# 4. Create Preprocessing Pipeline
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 5. Split into Train, Validation and Test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\nTraining Data:", X_train.shape)
print("Validation Data:", X_val.shape)
print("Testing Data:", X_test.shape)

# 6. Define Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

best_model = None
best_model_name = None
best_f1 = -1

# 7. Train and Compare Models
for name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    score = f1_score(y_val, predictions)

    print(f"\n{name}")
    print("Validation F1 Score:", round(score, 4))

    if score > best_f1:
        best_f1 = score
        best_model = pipeline
        best_model_name = name

# 8. Retrain Best Model on Train + Validation Data
best_model.fit(X_train_val, y_train_val)

# 9. Final Test Evaluation
test_predictions = best_model.predict(X_test)

print("\n========== FINAL TEST RESULTS ==========")
print("Best Model:", best_model_name)
print("Accuracy:", round(accuracy_score(y_test, test_predictions), 4))
print("Precision:", round(precision_score(y_test, test_predictions), 4))
print("Recall:", round(recall_score(y_test, test_predictions), 4))
print("F1 Score:", round(f1_score(y_test, test_predictions), 4))

# 10. Save Complete Pipeline
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/churn_pipeline.pkl")

print("\nComplete Churn Pipeline Saved Successfully!")
