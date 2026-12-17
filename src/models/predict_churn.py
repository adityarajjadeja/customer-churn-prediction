
import joblib
import pandas as pd

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "best_churn_model.joblib"

print("\n========== CUSTOMER CHURN PREDICTION ==========")

# Load saved model and preprocessor
saved_artifact = joblib.load(MODEL_PATH)

model = saved_artifact["model"]
preprocessor = saved_artifact["preprocessor"]
feature_columns = saved_artifact["feature_columns"]

# Enter customer information
customer = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 85.50,
    "TotalCharges": 1026.00
}

# Convert customer details into DataFrame
customer_df = pd.DataFrame([customer])

# Keep columns in the exact training order
customer_df = customer_df[feature_columns]

# Apply the saved preprocessing pipeline
customer_processed = preprocessor.transform(customer_df)

# Make prediction
prediction = model.predict(customer_processed)[0]
probability = model.predict_proba(customer_processed)[0][1]

print("\n========== PREDICTION RESULT ==========")

if prediction == 1:
    print("Prediction: CUSTOMER LIKELY TO CHURN")
else:
    print("Prediction: CUSTOMER LIKELY TO STAY")

print(f"Churn Probability: {probability * 100:.2f}%")

print("\n======================================")
