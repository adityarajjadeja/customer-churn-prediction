
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Telco-Customer-Churn.csv"
)

OUTPUT_PATH = PROJECT_ROOT / "data" / "processed"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n========== LOADING DATASET ==========")

df = pd.read_csv(DATA_PATH)

print("Original Shape:", df.shape)

# Remove unwanted spaces from column names
df.columns = df.columns.str.strip()

# Clean text values
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].str.strip()

# ==========================================
# 3. REMOVE DUPLICATES
# ==========================================

print("\n========== DUPLICATE CHECK ==========")

duplicate_count = df.duplicated().sum()

print("Duplicate Records:", duplicate_count)

if duplicate_count > 0:
    df = df.drop_duplicates()

print("Shape After Duplicate Removal:", df.shape)

# ==========================================
# 4. REMOVE CUSTOMER ID
# ==========================================

print("\n========== REMOVING CUSTOMER ID ==========")

if "customerID" in df.columns:
    df = df.drop(columns=["customerID"])

print("CustomerID removed successfully.")

# ==========================================
# 5. CORRECT DATA TYPES
# ==========================================

print("\n========== DATA TYPE CORRECTION ==========")

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

print(df.dtypes)

# ==========================================
# 6. HANDLE TARGET VARIABLE
# ==========================================

print("\n========== TARGET VARIABLE ==========")

df = df[df["Churn"].isin(["Yes", "No"])].copy()

df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

print("Target converted successfully.")

print(df["Churn"].value_counts())

# ==========================================
# 7. SEPARATE FEATURES AND TARGET
# ==========================================

print("\n========== FEATURE SEPARATION ==========")

X = df.drop(columns=["Churn"])
y = df["Churn"]

print("Feature Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================================
# 8. IDENTIFY NUMERICAL AND CATEGORICAL
# ==========================================

numeric_features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    column for column in X.columns
    if column not in numeric_features
]

print("\nNumerical Features:")
print(numeric_features)

print("\nCategorical Features:")
print(categorical_features)

# ==========================================
# 9. TRAIN-TEST SPLIT
# ==========================================

print("\n========== TRAIN TEST SPLIT ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("Training Target Distribution:")
print(y_train.value_counts(normalize=True).round(3))

print("Testing Target Distribution:")
print(y_test.value_counts(normalize=True).round(3))

# ==========================================
# 10. NUMERICAL PREPROCESSING
# ==========================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# ==========================================
# 11. CATEGORICAL PREPROCESSING
# ==========================================

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)

# ==========================================
# 12. COMBINE PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ==========================================
# 13. FIT AND TRANSFORM TRAINING DATA
# ==========================================

print("\n========== PREPROCESSING ==========")

X_train_processed = preprocessor.fit_transform(X_train)

# Only transform test data.
# Do NOT fit the preprocessor on test data.

X_test_processed = preprocessor.transform(X_test)

print("Training Data Processed:", X_train_processed.shape)
print("Testing Data Processed:", X_test_processed.shape)

# ==========================================
# 14. FEATURE NAMES
# ==========================================

feature_names = preprocessor.get_feature_names_out()

print("\nTotal Processed Features:", len(feature_names))

# ==========================================
# 15. SAVE PREPROCESSING ARTIFACTS
# ==========================================

artifacts = {
    "preprocessor": preprocessor,
    "X_train": X_train,
    "X_test": X_test,
    "y_train": y_train,
    "y_test": y_test,
    "X_train_processed": X_train_processed,
    "X_test_processed": X_test_processed,
    "feature_names": feature_names,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features
}

joblib.dump(
    artifacts,
    OUTPUT_PATH / "preprocessing_artifacts.joblib"
)

print("\nPreprocessing artifacts saved successfully!")

# ==========================================
# 16. COMPLETION
# ==========================================

print("\n========== PREPROCESSING COMPLETED ==========")

print("Final Training Shape:", X_train_processed.shape)
print("Final Testing Shape:", X_test_processed.shape)

print("\nAll preprocessing operations completed!")
