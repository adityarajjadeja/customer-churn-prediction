
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"

FIGURES_PATH = PROJECT_ROOT / "reports" / "figures"
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

print("\n========== EDA STARTED ==========")
print("Dataset Shape:", df.shape)

# Convert numeric columns for analysis only.
# The original dataframe's TotalCharges is preserved.
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# ==========================================
# 3. MISSING VALUE ANALYSIS
# ==========================================

print("\n========== MISSING VALUES ==========")

missing = df.isnull().sum()

print(missing[missing > 0])

if missing.sum() > 0:
    plt.figure(figsize=(10, 5))
    missing[missing > 0].plot(kind="bar")
    plt.title("Missing Values by Column")
    plt.ylabel("Number of Missing Values")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(FIGURES_PATH / "missing_values.png")
    plt.show()
else:
    print("No missing values found.")

# ==========================================
# 4. DUPLICATE ANALYSIS
# ==========================================

print("\n========== DUPLICATE ANALYSIS ==========")

print("Duplicate Records:", df.duplicated().sum())

# ==========================================
# 5. CHURN DISTRIBUTION
# ==========================================

print("\n========== CHURN DISTRIBUTION ==========")

print(df["Churn"].value_counts())

print("\nChurn Percentage:")

print(
    df["Churn"].value_counts(normalize=True).mul(100).round(2)
)

plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn", hue="Churn", legend=False)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig(FIGURES_PATH / "churn_distribution.png")
plt.show()

# ==========================================
# 6. DEMOGRAPHIC ANALYSIS
# ==========================================

print("\n========== DEMOGRAPHIC ANALYSIS ==========")

demographic_columns = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents"
]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for column, ax in zip(demographic_columns, axes.flatten()):

    sns.countplot(
        data=df,
        x=column,
        hue="Churn",
        ax=ax
    )

    ax.set_title(f"{column} vs Churn")
    ax.set_xlabel(column)
    ax.set_ylabel("Number of Customers")

plt.tight_layout()
plt.savefig(FIGURES_PATH / "demographic_analysis.png")
plt.show()

# ==========================================
# 7. CONTRACT TYPE ANALYSIS
# ==========================================

print("\n========== CONTRACT ANALYSIS ==========")

contract_churn = (
    df.groupby("Contract")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

print(contract_churn.round(2))

plt.figure(figsize=(9, 5))

sns.barplot(
    x=contract_churn.index,
    y=contract_churn.values
)

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Churn Rate (%)")

plt.tight_layout()
plt.savefig(FIGURES_PATH / "contract_analysis.png")
plt.show()

# ==========================================
# 8. MONTHLY CHARGES ANALYSIS
# ==========================================

print("\n========== MONTHLY CHARGES ANALYSIS ==========")

print(df.groupby("Churn")["MonthlyCharges"].describe())

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="MonthlyCharges",
    hue="Churn",
    bins=30,
    kde=True,
    element="step"
)

plt.title("Monthly Charges Distribution by Churn")
plt.xlabel("Monthly Charges")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig(FIGURES_PATH / "monthly_charges.png")
plt.show()

# ==========================================
# 9. TENURE ANALYSIS
# ==========================================

print("\n========== TENURE ANALYSIS ==========")

print(df.groupby("Churn")["tenure"].describe())

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="tenure",
    hue="Churn",
    bins=30,
    kde=True,
    element="step"
)

plt.title("Customer Tenure Distribution by Churn")
plt.xlabel("Tenure (Months)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig(FIGURES_PATH / "tenure_analysis.png")
plt.show()

# ==========================================
# 10. PAYMENT METHOD ANALYSIS
# ==========================================

print("\n========== PAYMENT METHOD ANALYSIS ==========")

payment_churn = (
    df.groupby("PaymentMethod")["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

print(payment_churn.round(2))

plt.figure(figsize=(11, 5))

sns.barplot(
    x=payment_churn.index,
    y=payment_churn.values
)

plt.title("Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Churn Rate (%)")

plt.xticks(rotation=25, ha="right")

plt.tight_layout()
plt.savefig(FIGURES_PATH / "payment_method_analysis.png")
plt.show()

# ==========================================
# 11. CATEGORICAL FEATURE ANALYSIS
# ==========================================

print("\n========== SERVICE ANALYSIS ==========")

service_columns = [
    "PhoneService",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling"
]

fig, axes = plt.subplots(3, 3, figsize=(17, 13))

for column, ax in zip(service_columns, axes.flatten()):

    sns.countplot(
        data=df,
        x=column,
        hue="Churn",
        ax=ax
    )

    ax.set_title(f"{column} vs Churn")
    ax.tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(FIGURES_PATH / "service_analysis.png")
plt.show()

# ==========================================
# 12. CORRELATION ANALYSIS
# ==========================================

print("\n========== CORRELATION ANALYSIS ==========")

correlation_df = df.select_dtypes(include=np.number)

correlation = correlation_df.corr()

print(correlation.round(2))

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Numerical Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig(FIGURES_PATH / "correlation_heatmap.png")
plt.show()

# ==========================================
# 13. SAVE CHURN RATE SUMMARY
# ==========================================

summary = pd.DataFrame({
    "Metric": [
        "Total Customers",
        "Churned Customers",
        "Retained Customers",
        "Overall Churn Rate (%)"
    ],
    "Value": [
        len(df),
        (df["Churn"] == "Yes").sum(),
        (df["Churn"] == "No").sum(),
        round((df["Churn"] == "Yes").mean() * 100, 2)
    ]
})

print("\n========== BUSINESS SUMMARY ==========")
print(summary)

summary.to_csv(
    PROJECT_ROOT / "reports" / "eda_summary.csv",
    index=False
)

# ==========================================
# 14. COMPLETION
# ==========================================

print("\n========== EDA COMPLETED ==========")

print("Graphs saved in:", FIGURES_PATH)
print("Summary saved in reports/eda_summary.csv")
