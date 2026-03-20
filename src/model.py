"""
Model Definition and Training
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential


# Load preprocessed and normalized training data
X_train = np.load(os.path.join('data', 'processed', 'X_train_normalized.npy'))
y_train = np.load(os.path.join('data', 'processed', 'y_train.npy'))


# Define the neural network architecture
model = Sequential(
    [
        Dense(25, activation='relu',    name='hidden_layer_1'),
        Dense(1,  activation='sigmoid', name='output_layer'),
    ],
    name='heart_disease_predictor'
)
model.summary()

# Compile the model with binary cross-entropy loss for binary classification
learning_rate = 0.001
model.compile(
    loss='binary_crossentropy',
    optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
    metrics=['accuracy']
)

# Train the model on the training data
model.fit(X_train, y_train, epochs=100)
model.save(os.path.join('models', 'heart_disease_predictor_v1.keras'))
