
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.inspection import permutation_importance

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "preprocessing_artifacts.joblib"
)

MODEL_PATH = (
    PROJECT_ROOT / "models" / "trained_models.joblib"
)

REPORT_PATH = PROJECT_ROOT / "reports"
FIGURE_PATH = REPORT_PATH / "figures"

REPORT_PATH.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

# Load data and models
print("\n========== LOADING DATA ==========")

artifacts = joblib.load(ARTIFACT_PATH)
models = joblib.load(MODEL_PATH)

X_test = artifacts["X_test"]
X_test_processed = artifacts["X_test_processed"]
y_test = artifacts["y_test"]

preprocessor = artifacts["preprocessor"]

feature_names = preprocessor.get_feature_names_out()

print("Original test data:", X_test.shape)
print("Processed test data:", X_test_processed.shape)

# 1. Random Forest built-in feature importance
print("\n========== RANDOM FOREST FEATURE IMPORTANCE ==========")

rf_model = models["Random Forest"]

rf_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

rf_importance = rf_importance.sort_values(
    by="Importance", ascending=False
)

print("\nTop 15 important features:")
print(rf_importance.head(15).to_string(index=False))

rf_importance.to_csv(
    REPORT_PATH / "random_forest_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=rf_importance.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Features - Random Forest")
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "random_forest_feature_importance.png"
)

plt.close()

# 2. XGBoost built-in feature importance
print("\n========== XGBOOST FEATURE IMPORTANCE ==========")

xgb_model = models["XGBoost"]

xgb_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": xgb_model.feature_importances_
})

xgb_importance = xgb_importance.sort_values(
    by="Importance", ascending=False
)

print("\nTop 15 important features:")
print(xgb_importance.head(15).to_string(index=False))

xgb_importance.to_csv(
    REPORT_PATH / "xgboost_feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 7))

sns.barplot(
    data=xgb_importance.head(15),
    x="Importance",
    y="Feature"
)

plt.title("Top 15 Features - XGBoost")
plt.tight_layout()

plt.savefig(
    FIGURE_PATH / "xgboost_feature_importance.png"
)

plt.close()

# 3. Permutation importance
# This evaluates how much model performance changes
# when a feature's values are randomly shuffled.

print("\n========== PERMUTATION IMPORTANCE ==========")

for model_name in ["Logistic Regression", "Random Forest", "XGBoost"]:

    print(f"\nCalculating for {model_name}...")

    model = models[model_name]

    permutation = permutation_importance(
        model,
        X_test_processed,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="f1",
        n_jobs=-1
    )

    permutation_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": permutation.importances_mean,
        "Std": permutation.importances_std
    })

    permutation_df = permutation_df.sort_values(
        by="Importance", ascending=False
    )

    print("\nTop 15 features:")
    print(permutation_df.head(15).to_string(index=False))

    filename = model_name.lower().replace(" ", "_")

    permutation_df.to_csv(
        REPORT_PATH / f"{filename}_permutation_importance.csv",
        index=False
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=permutation_df.head(15),
        x="Importance",
        y="Feature"
    )

    plt.title(f"Permutation Importance - {model_name}")
    plt.tight_layout()

    plt.savefig(
        FIGURE_PATH / f"{filename}_permutation_importance.png"
    )

    plt.close()

print("\n======================================")
print("FEATURE IMPORTANCE ANALYSIS COMPLETED")
print("======================================")
