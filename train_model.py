
# ============================================================
# DIAPREDICT - LOCAL MODEL TRAINING
# Logistic Regression + Random Forest + SHAP
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import os
import joblib
import shap
import sklearn
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

print("Starting DiaPredict model training...")
print("Scikit-learn version:", sklearn.__version__)

# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

df = pd.read_csv("diabetes.csv")

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

TARGET = "Outcome"

assert all(c in df.columns for c in FEATURES + [TARGET]), \
    "Dataset columns do not match expected PIMA columns."

X = df[FEATURES].copy()
y = df[TARGET].copy()

print("\nDataset shape:", df.shape)
print("Outcome distribution:")
print(y.value_counts())

# ------------------------------------------------------------
# 2. HANDLE INVALID ZERO MEASUREMENTS
# ------------------------------------------------------------

MISSING_ZERO_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

X[MISSING_ZERO_COLUMNS] = (
    X[MISSING_ZERO_COLUMNS].replace(0, np.nan)
)

# ------------------------------------------------------------
# 3. TRAIN TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ------------------------------------------------------------
# 4. LOGISTIC REGRESSION
# ------------------------------------------------------------

lr_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

lr_pipeline.fit(X_train, y_train)

# ------------------------------------------------------------
# 5. RANDOM FOREST
# ------------------------------------------------------------

rf_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="log2",
        max_depth=None,
        class_weight=None,
        random_state=42,
        n_jobs=-1
    ))
])

rf_pipeline.fit(X_train, y_train)

# ------------------------------------------------------------
# 6. EVALUATE BOTH MODELS
# ------------------------------------------------------------

def evaluate_model(name, fitted_model):

    predictions = fitted_model.predict(X_test)
    probabilities = fitted_model.predict_proba(X_test)[:, 1]

    result = {
        "Algorithm": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }

    return result


lr_results = evaluate_model(
    "Logistic Regression", lr_pipeline
)

rf_results = evaluate_model(
    "Random Forest", rf_pipeline
)

comparison = pd.DataFrame([
    lr_results,
    rf_results
])

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

# ------------------------------------------------------------
# 7. SELECT FINAL MODEL
# ------------------------------------------------------------

# Random Forest is retained as the project model based on
# the earlier comparison. Both results are reported honestly.
final_model = rf_pipeline

final_predictions = final_model.predict(X_test)
final_probabilities = final_model.predict_proba(X_test)[:, 1]

final_metrics = {
    "accuracy": accuracy_score(y_test, final_predictions),
    "precision": precision_score(
        y_test, final_predictions, zero_division=0
    ),
    "recall": recall_score(
        y_test, final_predictions, zero_division=0
    ),
    "f1": f1_score(
        y_test, final_predictions, zero_division=0
    ),
    "roc_auc": roc_auc_score(y_test, final_probabilities)
}

final_cm = confusion_matrix(y_test, final_predictions)

print("\nSelected Model: Random Forest")
print("\nFinal Metrics:")

for name, value in final_metrics.items():
    print(f"{name}: {value:.4f}")

print("\nConfusion Matrix:")
print(final_cm)

# ------------------------------------------------------------
# 8. SHAP EXPLAINABILITY
# ------------------------------------------------------------

print("\nGenerating SHAP explanations...")

rf_classifier = final_model.named_steps["classifier"]
imputer = final_model.named_steps["imputer"]

X_test_transformed = imputer.transform(X_test)

explainer = shap.TreeExplainer(rf_classifier)

raw_shap_values = explainer.shap_values(
    X_test_transformed
)

# Extract diabetic class (class 1) SHAP values
if isinstance(raw_shap_values, list):

    positive_shap_values = np.asarray(
        raw_shap_values[1]
    )

else:

    raw_shap_values = np.asarray(raw_shap_values)

    if raw_shap_values.ndim == 3:
        positive_shap_values = raw_shap_values[:, :, 1]
    else:
        positive_shap_values = raw_shap_values

expected = np.asarray(explainer.expected_value).reshape(-1)

positive_base_value = float(
    expected[1] if len(expected) > 1 else expected[0]
)

global_importance = np.abs(
    positive_shap_values
).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": global_importance
}).sort_values("Importance", ascending=False)

print("\nSHAP Feature Importance:")
print(importance_df.to_string(index=False))

# ------------------------------------------------------------
# 9. SAVE FINAL MODEL AND EXPLANATION DATA
# ------------------------------------------------------------

bundle = {
    "model": final_model,
    "features": FEATURES,
    "missing_zero_columns": MISSING_ZERO_COLUMNS,
    "metrics": final_metrics,
    "confusion_matrix": final_cm,
    "comparison": comparison,
    "shap_values": positive_shap_values,
    "shap_base_value": positive_base_value,
    "X_test_transformed": X_test_transformed,
    "global_importance": importance_df,
    "sklearn_version": sklearn.__version__
}

joblib.dump(
    bundle,
    "final_diabetes_model.joblib"
)

print("\n====================================")
print("DIAPREDICT MODEL TRAINING COMPLETED")
print("RANDOM FOREST MODEL SAVED")
print("SHAP EXPLANATIONS SAVED")
print("====================================")
