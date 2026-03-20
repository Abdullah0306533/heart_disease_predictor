"""Evaluate the heart disease classifier on the held-out test set."""

import os

import numpy as np
from keras.models import load_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

# Probabilities at or above this threshold are classified as positive (heart disease present).
# Lower values favor recall; higher values favor precision.
CLASSIFICATION_THRESHOLD = 0.3

DATA_DIR   = os.path.join("data", "processed")
MODELS_DIR = "models"

X_test = np.load(os.path.join(DATA_DIR, "X_test_normalized.npy"))
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

model = load_model(os.path.join(MODELS_DIR, "heart_disease_predictor_v1.keras"))

y_pred_proba = model.predict(X_test).flatten()  # sigmoid probabilities, shape (n_samples,)
y_pred = (y_pred_proba >= CLASSIFICATION_THRESHOLD).astype(int)  # binary predictions

accuracy = accuracy_score(y_test, y_pred)
roc_auc  = roc_auc_score(y_test, y_pred_proba)
conf_mat = confusion_matrix(y_test, y_pred)
class_rep = classification_report(y_test, y_pred, target_names=["No Disease", "Heart Disease"])

print("=" * 55)
print("          Heart Disease Model — Evaluation Report")
print("=" * 55)
print(f"  Decision threshold : {CLASSIFICATION_THRESHOLD}")
print(f"  Test samples       : {len(y_test)}")
print("-" * 55)
print(f"  Accuracy           : {accuracy:.4f}")
print(f"  ROC-AUC            : {roc_auc:.4f}")
print("-" * 55)
print("\nConfusion Matrix (rows = actual, cols = predicted):\n")
print(conf_mat)
print("\nDetailed Classification Report:\n")
print(class_rep)