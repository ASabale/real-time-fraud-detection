"""
Supervised Model Training Module
==================================
Trains an XGBoost classifier on labeled fraud data.
Handles class imbalance with SMOTE, tunes hyperparameters
using the validation set, and logs everything to MLflow.
"""

import logging
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import mlflow
import mlflow.xgboost
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)
from imblearn.over_sampling import SMOTE

logger = logging.getLogger(__name__)


def train_supervised_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    apply_smote: bool = True,
    xgb_params: Dict[str, Any] = None,
) -> Tuple[XGBClassifier, Dict[str, float]]:
    """
    Train an XGBoost classifier with SMOTE oversampling.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training labels (fraud_bool).
    X_val : pd.DataFrame
        Validation features (for early stopping + evaluation).
    y_val : pd.Series
        Validation labels.
    apply_smote : bool
        Whether to apply SMOTE to handle class imbalance.
    xgb_params : dict, optional
        Override default XGBoost hyperparameters.

    Returns
    -------
    (model, metrics) tuple.
    """
    logger.info("Training supervised model (XGBoost)...")
    logger.info(
        "Train set: %d rows | Fraud ratio: %.3f",
        len(X_train),
        y_train.mean(),
    )

    # --- SMOTE oversampling ---
    if apply_smote:
        logger.info("Applying SMOTE to balance training data...")
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        logger.info(
            "After SMOTE: %d rows | Fraud ratio: %.3f",
            len(X_train_resampled),
            y_train_resampled.mean(),
        )
    else:
        X_train_resampled = X_train
        y_train_resampled = y_train

    # --- Default hyperparameters ---
    default_params = {
        "n_estimators": 300,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "scale_pos_weight": 1.0,  # Already balanced via SMOTE
        "random_state": 42,
        "eval_metric": "logloss",
        "early_stopping_rounds": 20,
    }
    if xgb_params:
        default_params.update(xgb_params)

    early_stopping = default_params.pop("early_stopping_rounds", 20)

    # --- Train ---
    model = XGBClassifier(**default_params)
    model.fit(
        X_train_resampled,
        y_train_resampled,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    # --- Evaluate on validation set ---
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    metrics = {
        "supervised_accuracy": accuracy_score(y_val, y_pred),
        "supervised_precision": precision_score(y_val, y_pred, zero_division=0),
        "supervised_recall": recall_score(y_val, y_pred, zero_division=0),
        "supervised_f1": f1_score(y_val, y_pred, zero_division=0),
        "supervised_auc_roc": roc_auc_score(y_val, y_prob),
    }

    logger.info("Supervised model validation metrics:")
    for k, v in metrics.items():
        logger.info("  %s: %.4f", k, v)

    logger.info("\nClassification Report:\n%s", classification_report(y_val, y_pred))

    return model, metrics


def retrain_on_combined(
    model_params: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    apply_smote: bool = True,
) -> XGBClassifier:
    """
    Retrain model on combined Train + Validation data (Step 2 of training philosophy).

    Parameters
    ----------
    model_params : dict
        Hyperparameters from the tuned model.
    X_train, y_train : Training data.
    X_val, y_val : Validation data to combine.
    apply_smote : bool

    Returns
    -------
    Retrained XGBClassifier.
    """
    logger.info("Retraining supervised model on Train + Validation combined...")

    X_combined = pd.concat([X_train, X_val], ignore_index=True)
    y_combined = pd.concat([y_train, y_val], ignore_index=True)

    if apply_smote:
        smote = SMOTE(random_state=42)
        X_combined, y_combined = smote.fit_resample(X_combined, y_combined)

    params = model_params.copy()
    params.pop("early_stopping_rounds", None)

    model = XGBClassifier(**params)
    model.fit(X_combined, y_combined, verbose=False)

    logger.info("Retrained model on %d rows.", len(X_combined))
    return model
