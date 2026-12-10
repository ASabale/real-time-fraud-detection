"""
Autoencoder Training Module
=============================
Trains a feedforward autoencoder on NORMAL (non-fraud) transactions
to learn the distribution of legitimate behavior.

At inference time, high reconstruction error = anomalous = potential fraud.
"""

import logging
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _build_autoencoder(input_dim: int):
    """
    Build a symmetric feedforward autoencoder using Keras.

    Architecture:
      Encoder: input_dim -> 64 -> 32 -> 16 (bottleneck)
      Decoder: 16 -> 32 -> 64 -> input_dim
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    # Encoder
    inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(64, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    encoded = layers.Dense(16, activation="relu", name="bottleneck")(x)

    # Decoder
    x = layers.Dense(32, activation="relu")(encoded)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    decoded = layers.Dense(input_dim, activation="linear")(x)

    autoencoder = keras.Model(inputs, decoded, name="fraud_autoencoder")
    autoencoder.compile(optimizer="adam", loss="mse", metrics=["mae"])

    return autoencoder


def train_autoencoder(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    epochs: int = 50,
    batch_size: int = 256,
) -> Tuple[object, float, Dict[str, float]]:
    """
    Train autoencoder on normal (non-fraud) transactions.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels (used to select normal transactions only).
    X_val : pd.DataFrame
        Validation features.
    y_val : pd.Series
        Validation labels (used for threshold determination + metrics).
    epochs : int
        Max training epochs.
    batch_size : int

    Returns
    -------
    (autoencoder_model, threshold, metrics) tuple.
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping

    logger.info("Training autoencoder on normal transactions...")

    # --- Train only on NON-FRAUD data ---
    X_train_normal = X_train[y_train == 0].values.astype(np.float32)
    logger.info(
        "Normal training samples: %d (out of %d total)",
        len(X_train_normal),
        len(X_train),
    )

    input_dim = X_train_normal.shape[1]
    autoencoder = _build_autoencoder(input_dim)
    autoencoder.summary(print_fn=logger.info)

    # --- Train ---
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    # Use normal validation data for early stopping
    X_val_normal = X_val[y_val == 0].values.astype(np.float32)

    history = autoencoder.fit(
        X_train_normal,
        X_train_normal,  # autoencoder: input == target
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val_normal, X_val_normal),
        callbacks=[early_stop],
        verbose=1,
    )

    # --- Determine threshold from validation set ---
    # Compute reconstruction error for ALL validation data (normal + fraud)
    X_val_all = X_val.values.astype(np.float32)
    reconstructions = autoencoder.predict(X_val_all, verbose=0)
    reconstruction_errors = np.mean(np.square(X_val_all - reconstructions), axis=1)

    # Threshold: based on normal transactions + margin
    normal_errors = reconstruction_errors[y_val.values == 0]
    fraud_errors = reconstruction_errors[y_val.values == 1]

    # Use 95th percentile of normal errors as threshold
    threshold = float(np.percentile(normal_errors, 95))
    logger.info("Autoencoder threshold (95th percentile of normal errors): %.6f", threshold)
    logger.info(
        "Normal error stats: mean=%.6f, std=%.6f, max=%.6f",
        normal_errors.mean(),
        normal_errors.std(),
        normal_errors.max(),
    )
    logger.info(
        "Fraud error stats: mean=%.6f, std=%.6f, min=%.6f",
        fraud_errors.mean() if len(fraud_errors) > 0 else 0,
        fraud_errors.std() if len(fraud_errors) > 0 else 0,
        fraud_errors.min() if len(fraud_errors) > 0 else 0,
    )

    # --- Compute metrics using threshold ---
    predicted_fraud = (reconstruction_errors > threshold).astype(int)
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
    )

    # Normalize errors to [0, 1] for AUC calculation
    max_error = reconstruction_errors.max()
    normalized_errors = reconstruction_errors / max_error if max_error > 0 else reconstruction_errors

    metrics = {
        "autoencoder_accuracy": accuracy_score(y_val, predicted_fraud),
        "autoencoder_precision": precision_score(y_val, predicted_fraud, zero_division=0),
        "autoencoder_recall": recall_score(y_val, predicted_fraud, zero_division=0),
        "autoencoder_f1": f1_score(y_val, predicted_fraud, zero_division=0),
        "autoencoder_auc_roc": roc_auc_score(y_val, normalized_errors),
        "autoencoder_threshold": threshold,
        "autoencoder_epochs_trained": len(history.history["loss"]),
    }

    logger.info("Autoencoder validation metrics:")
    for k, v in metrics.items():
        logger.info("  %s: %.4f", k, v)

    return autoencoder, threshold, metrics


def compute_anomaly_scores(
    autoencoder,
    X: pd.DataFrame,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute normalized anomaly scores for a batch of data.

    Parameters
    ----------
    autoencoder : Keras model
    X : pd.DataFrame
        Feature data.
    threshold : float
        Reconstruction error threshold.

    Returns
    -------
    (anomaly_scores, predicted_labels) tuple.
      anomaly_scores: normalized [0, 1] where higher = more anomalous
      predicted_labels: 0 or 1 based on threshold
    """
    X_arr = X.values.astype(np.float32)
    reconstructions = autoencoder.predict(X_arr, verbose=0)
    errors = np.mean(np.square(X_arr - reconstructions), axis=1)

    # Normalize to [0, 1] using threshold as reference
    # Scores near 0 = normal, scores near/above 1 = anomalous
    anomaly_scores = np.clip(errors / (threshold * 2), 0.0, 1.0)
    predicted_labels = (errors > threshold).astype(int)

    return anomaly_scores, predicted_labels
