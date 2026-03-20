import pandas as pd
import tensorflow as tf
import numpy as np
from sklearn.model_selection import train_test_split
import os

"""
Preprocessing Pipeline:
1. Separate features (X) and target (y)
2. One-hot encode categorical columns
3. Split into train/test sets
4. Fit normalization layer on training data only
5. Apply normalization to both train and test sets
"""

# Load raw dataset
df = pd.read_csv(os.path.join('data', 'raw', 'Heart_disease_cleveland_new.csv'))

# Separate features and target variable
features = df.drop('target', axis=1)
target = df['target']

# One-hot encode categorical columns to avoid implying false ordinal relationships
features_encoded = pd.get_dummies(features, columns=['cp', 'restecg', 'slope', 'thal', 'ca'], dummy_na=False)

# Convert boolean columns to integers (0/1)
features_encoded = features_encoded.astype(int)

# Split into training and test sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(features_encoded, target, test_size=0.2, random_state=7)

# Convert training data to NumPy arrays for compatibility with Keras
X_train_array = X_train.to_numpy()
y_train_array = y_train.to_numpy()

# Fit normalization layer on training data only to prevent data leakage
normalization_layer = tf.keras.layers.Normalization(axis=-1)
normalization_layer.adapt(X_train_array)

# Apply normalization to both training and test sets
X_train_normalized = normalization_layer(X_train_array)
X_test_normalized = normalization_layer(X_test)

print(X_train_normalized.shape)
print(X_test_normalized.shape)

np.save(os.path.join('data', 'processed', 'X_train_normalized.npy'), X_train_normalized)
np.save(os.path.join('data', 'processed', 'y_train.npy'), y_train)
np.save(os.path.join('data', 'processed', 'y_test.npy'), y_test)
np.save(os.path.join('data', 'processed', 'X_test_normalized.npy'), X_test_normalized)
