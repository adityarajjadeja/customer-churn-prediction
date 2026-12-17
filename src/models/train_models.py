
import pandas as pd
import joblib

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from xgboost import XGBClassifier

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "preprocessing_artifacts.joblib"
)

MODEL_PATH = PROJECT_ROOT / "models"
REPORT_PATH = PROJECT_ROOT / "reports"

MODEL_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD PREPROCESSED DATA
# ==========================================

print("\n========== LOADING DATA ==========")

artifacts = joblib.load(ARTIFACT_PATH)

X_train = artifacts["X_train_processed"]
X_test = artifacts["X_test_processed"]

y_train = artifacts["y_train"]
y_test = artifacts["y_test"]

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ==========================================
# 3. DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=8,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}

# ==========================================
# 4. TRAIN MODELS
# ==========================================

print("\n========== MODEL TRAINING ==========")

trained_models = {}
results = []

for name, model in models.items():

    print(f"\nTraining: {name}")

    # Train model
    model.fit(X_train, y_train)

    # Generate predictions
    predictions = model.predict(X_test)

    # Calculate preliminary accuracy
    accuracy = accuracy_score(y_test, predictions)

    # Store trained model
    trained_models[name] = model

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

    print("Training completed!")
    print(f"Preliminary Accuracy: {accuracy:.4f}")

# ==========================================
# 5. COMPARE MODELS
# ==========================================

print("\n========== MODEL COMPARISON ==========")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print(results_df.to_string(index=False))

# ==========================================
# 6. SAVE TRAINED MODELS
# ==========================================

print("\n========== SAVING MODELS ==========")

joblib.dump(
    trained_models,
    MODEL_PATH / "trained_models.joblib"
)

print("All trained models saved successfully!")

# ==========================================
# 7. SAVE COMPARISON RESULTS
# ==========================================

results_df.to_csv(
    REPORT_PATH / "model_comparison.csv",
    index=False
)

print("Model comparison saved successfully!")

# ==========================================
# 8. COMPLETION
# ==========================================

print("\n====================================")
print("MACHINE LEARNING TRAINING COMPLETED")
print("====================================")
