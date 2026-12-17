
import pandas as pd
import joblib

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EVALUATION_PATH = PROJECT_ROOT / "reports" / "model_evaluation.csv"
MODELS_PATH = PROJECT_ROOT / "models" / "trained_models.joblib"
ARTIFACTS_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "preprocessing_artifacts.joblib"
)

OUTPUT_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"

print("\n========== LOADING PROJECT FILES ==========")

results = pd.read_csv(EVALUATION_PATH)
models = joblib.load(MODELS_PATH)
artifacts = joblib.load(ARTIFACTS_PATH)

# Select the model with the highest F1 score
best_model_name = results.sort_values(
    by="F1 Score", ascending=False
).iloc[0]["Model"]

best_model = models[best_model_name]

# Save model and its matching preprocessing pipeline together
final_artifact = {
    "model": best_model,
    "model_name": best_model_name,
    "preprocessor": artifacts["preprocessor"],
    "feature_columns": artifacts["X_train"].columns.tolist()
}

joblib.dump(final_artifact, OUTPUT_PATH)

print("\n========== BEST MODEL SELECTED ==========")
print("Best Model:", best_model_name)

print("\nModel Performance:")
print(
    results[results["Model"] == best_model_name].to_string(index=False)
)

print("\nSaved successfully at:")
print(OUTPUT_PATH)

print("\nBEST MODEL SAVING COMPLETED!")
