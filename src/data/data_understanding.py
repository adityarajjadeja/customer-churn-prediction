
import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT DATASET LOCATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Telco-Customer-Churn.csv"
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n========== CUSTOMER CHURN PROJECT ==========")

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")

# ==========================================
# 3. DISPLAY FIRST FIVE ROWS
# ==========================================

print("\n========== FIRST FIVE ROWS ==========")

print(df.head())

# ==========================================
# 4. DISPLAY LAST FIVE ROWS
# ==========================================

print("\n========== LAST FIVE ROWS ==========")

print(df.tail())

# ==========================================
# 5. DATASET SHAPE
# ==========================================

print("\n========== DATASET SHAPE ==========")

print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

# ==========================================
# 6. COLUMN INFORMATION
# ==========================================

print("\n========== COLUMN NAMES ==========")

print(df.columns.tolist())

# ==========================================
# 7. DATA TYPES
# ==========================================

print("\n========== DATA TYPES ==========")

print(df.dtypes)

# ==========================================
# 8. DATASET INFORMATION
# ==========================================

print("\n========== DATASET INFORMATION ==========")

df.info()

# ==========================================
# 9. MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

# ==========================================
# 10. DUPLICATE RECORDS
# ==========================================

print("\n========== DUPLICATE RECORDS ==========")

print("Total Duplicates:", df.duplicated().sum())

# ==========================================
# 11. TARGET VARIABLE ANALYSIS
# ==========================================

print("\n========== CHURN DISTRIBUTION ==========")

print(df["Churn"].value_counts())

print("\nChurn Percentage:")

print(
    df["Churn"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# ==========================================
# 12. STATISTICAL SUMMARY
# ==========================================

print("\n========== STATISTICAL SUMMARY ==========")

print(df.describe(include="all").T)

# ==========================================
# 13. COMPLETION
# ==========================================

print("\n==========================================")
print("DATA UNDERSTANDING COMPLETED SUCCESSFULLY!")
print("==========================================")
