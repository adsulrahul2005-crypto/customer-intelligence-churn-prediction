
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# Load Dataset
df = pd.read_csv(
    "data/processed/model_ready_data.csv"
)

# Features and Target
X = df.drop("Churn", axis=1)
y = df["Churn"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced"
    )
}

# Model Comparison
best_model = None
best_score = -1
best_name = ""

for name, model in models.items():

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    score = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    print(name, "F1 Score:", score)

    if score > best_score:
        best_score = score
        best_model = model
        best_name = name

# Save Model and Scaler
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/best_churn_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

# Save Feature Names
joblib.dump(X.columns.tolist(), "models/feature_names.pkl")

print("\nBest Model:", best_name)
print("Best F1 Score:", best_score)
print("\nModel Saved Successfully!")
