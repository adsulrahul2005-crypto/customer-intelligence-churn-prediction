
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load New Pipeline
pipeline = joblib.load("models/churn_pipeline.pkl")

# Extract Preprocessor and Model
preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

# Get Transformed Feature Names
feature_names = preprocessor.get_feature_names_out()

# Get Feature Importance
if hasattr(model, "feature_importances_"):
    importance = model.feature_importances_

elif hasattr(model, "coef_"):
    importance = abs(model.coef_[0])

else:
    raise ValueError(
        "Selected model does not support feature importance."
    )

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort Features
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== TOP 10 CUSTOMER CHURN FACTORS ==========")

print(
    importance_df.head(10).to_string(index=False)
)

# Save Results
importance_df.to_csv(
    "models/feature_importance.csv",
    index=False
)

# Plot Top 10 Features
top_features = importance_df.head(10).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 10 Customer Churn Factors")
plt.xlabel("Importance")
plt.ylabel("Features")

plt.tight_layout()

plt.savefig("models/feature_importance.png")

plt.show()

print("\nFeature Importance Analysis Completed!")
