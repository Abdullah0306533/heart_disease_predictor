# Heart Disease Predictor

A binary classification model that predicts the presence of heart disease using a deep learning approach built with Keras and TensorFlow.

---

## Project Overview

This project trains a neural network on the [Kaggle Heart Disease dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) to classify patients as either having heart disease (1) or not (0). The model uses a custom decision threshold of **0.3** instead of the default 0.5, prioritising recall to minimise missed diagnoses — a medically sound trade-off.

---

## Model Performance

Evaluated on 61 held-out test samples:

| Metric | Score |
|---|---|
| Accuracy | 85.25% |
| ROC-AUC | 0.9235 |

**Confusion Matrix:**

```
                  Predicted: No Disease    Predicted: Heart Disease
Actual: No Disease         22                        7
Actual: Heart Disease       2                       30
```

**Classification Report:**

| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| No Disease | 0.92 | 0.76 | 0.83 |
| Heart Disease | 0.81 | 0.94 | 0.87 |
| **Weighted Avg** | **0.86** | **0.85** | **0.85** |

> The model catches **94% of actual heart disease cases** (30 out of 32). Only 2 patients with heart disease were missed.

---

## File Structure

```
heart_disease_predictor/
│
├── data/
│   ├── raw/                          # original dataset, never modified
│   └── processed/                    # cleaned and normalized data
│       ├── X_test_normalized.npy
│       └── y_test.npy
│
├── notebooks/
│   └── exploration.ipynb             # EDA and experimentation
│
├── src/
│   ├── data_preprocessing.py         # cleaning, normalization, train/test split
│   ├── model.py                      # model architecture and training
│   └── evaluate.py                   # metrics, confusion matrix, classification report
│
├── models/
│   └── heart_disease_predictor_v1.keras
│
├── requirements.txt                  # libraries and versions
└── README.md
```

---

## Tech Stack

- Python 3.12
- TensorFlow / Keras
- scikit-learn
- NumPy

---

## Author

**Abdullah Butt** — [github.com/Abdullah0306533](https://github.com/Abdullah0306533)
