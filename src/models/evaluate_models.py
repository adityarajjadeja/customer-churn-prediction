
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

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

# Load test data and trained models
print("\n========== LOADING PROJECT FILES ==========")

artifacts = joblib.load(ARTIFACT_PATH)
models = joblib.load(MODEL_PATH)

X_test = artifacts["X_test_processed"]
y_test = artifacts["y_test"]

print("Test data loaded:", X_test.shape)
print("Models loaded:", list(models.keys()))

# Evaluate each model
results = []
roc_data = {}

print("\n========== MODEL EVALUATION ==========")

for name, model in models.items():

    predictions = model.predict(X_test)

    # Probability of the positive class (Churn = 1)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })

    roc_data[name] = roc_curve(y_test, probabilities)

    print(f"\n{name}")
    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC AUC  :", round(auc, 4))

# Save comparison report
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="F1 Score", ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    REPORT_PATH / "model_evaluation.csv",
    index=False
)

# Confusion matrix for each model
print("\n========== CONFUSION MATRICES ==========")

for name, model in models.items():

    predictions = model.predict(X_test)

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )

    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        FIGURE_PATH / f"confusion_matrix_{filename}.png"
    )
    plt.close()

# ROC curve comparison
plt.figure(figsize=(9, 6))

for name, (fpr, tpr, thresholds) in roc_data.items():

    auc = results_df.loc[
        results_df["Model"] == name, "ROC AUC"
    ].iloc[0]

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Guess"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig(FIGURE_PATH / "roc_curve_comparison.png")
plt.close()

# Detailed classification report for every model
print("\n========== CLASSIFICATION REPORTS ==========")

for name, model in models.items():

    predictions = model.predict(X_test)

    print(f"\n{name}")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["No Churn", "Churn"],
            zero_division=0
        )
    )

print("\n======================================")
print("MODEL EVALUATION COMPLETED SUCCESSFULLY")
print("======================================")
