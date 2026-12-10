"""
Ensemble Model Builder
========================
Combines the supervised XGBoost model and the autoencoder into a
unified ensemble that can be registered as a single MLflow pyfunc model.

Ensemble strategy:
  - Supervised score: XGBoost probability of fraud [0, 1]
  - Autoencoder score: Normalized reconstruction error [0, 1]
  - Final score: Weighted combination, tuned on validation data
"""

import logging
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


class FraudEnsembleModel(mlflow.pyfunc.PythonModel):
    """
    MLflow PythonModel wrapper for the fraud detection ensemble.

    Combines:
      1. Supervised model (XGBoost) -> fraud probability
      2. Autoencoder -> anomaly score (normalized reconstruction error)
      3. Meta-learner (LogisticRegression) -> final ensemble prediction

    This class is serialized and loaded by MLflow for serving.
    """

    def __init__(
        self,
        supervised_model=None,
        autoencoder_model=None,
        autoencoder_threshold: float = 0.0,
        meta_learner=None,
        feature_engineer=None,
        feature_columns=None,
        decision_threshold: float = 0.5,
    ):
        self.supervised_model = supervised_model
        self.autoencoder_model = autoencoder_model
        self.autoencoder_threshold = autoencoder_threshold
        self.meta_learner = meta_learner
        self.feature_engineer = feature_engineer
        self.feature_columns = feature_columns or []
        self.decision_threshold = float(decision_threshold)

    def predict(self, context, model_input: pd.DataFrame) -> pd.DataFrame:
        """
        Score input data with the ensemble.

        Parameters
        ----------
        context : mlflow.pyfunc.PythonModelContext
        model_input : pd.DataFrame
            Raw (untransformed) feature data.

        Returns
        -------
        pd.DataFrame with columns:
          - fraud_score: ensemble probability [0, 1]
          - predicted_label: 0 or 1
          - supervised_score: XGBoost probability
          - autoencoder_score: normalized anomaly score
        """
        # Apply feature engineering if available
        if self.feature_engineer is not None:
            transformed = self.feature_engineer.transform(model_input)
        else:
            transformed = model_input

        available_cols = [c for c in self.feature_columns if c in transformed.columns]
        X = transformed[available_cols]

        # --- Supervised score ---
        sup_prob = self.supervised_model.predict_proba(X)[:, 1]

        # --- Autoencoder anomaly score ---
        X_arr = X.values.astype(np.float32)
        reconstructions = self.autoencoder_model.predict(X_arr, verbose=0)
        errors = np.mean(np.square(X_arr - reconstructions), axis=1)
        ae_scores = np.clip(errors / (self.autoencoder_threshold * 2), 0.0, 1.0)

        # --- Meta-learner ensemble ---
        if self.meta_learner is not None:
            meta_features = np.column_stack([sup_prob, ae_scores])
            ensemble_prob = self.meta_learner.predict_proba(meta_features)[:, 1]
        else:
            # Simple weighted average fallback
            ensemble_prob = 0.7 * sup_prob + 0.3 * ae_scores

        predicted_label = (ensemble_prob >= self.decision_threshold).astype(int)

        return pd.DataFrame(
            {
                "fraud_score": ensemble_prob,
                "predicted_label": predicted_label,
                "supervised_score": sup_prob,
                "autoencoder_score": ae_scores,
            }
        )


def build_and_evaluate_ensemble(
    supervised_model,
    autoencoder_model,
    autoencoder_threshold: float,
    feature_engineer,
    feature_columns: list,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    target_precision: float = 0.80,
) -> Tuple[FraudEnsembleModel, LogisticRegression, Dict[str, float]]:
    """
    Build ensemble by training a meta-learner on validation set scores.

    Parameters
    ----------
    supervised_model : XGBClassifier
    autoencoder_model : Keras model
    autoencoder_threshold : float
    feature_engineer : FeatureEngineer
    feature_columns : list
    X_val : pd.DataFrame
        Validation features (already transformed).
    y_val : pd.Series
        Validation labels.

    Returns
    -------
    (ensemble_model, meta_learner, metrics) tuple.
    """
    logger.info("Building ensemble model...")

    # --- Get individual model scores on validation set ---
    sup_prob = supervised_model.predict_proba(X_val)[:, 1]

    X_val_arr = X_val.values.astype(np.float32)
    reconstructions = autoencoder_model.predict(X_val_arr, verbose=0)
    errors = np.mean(np.square(X_val_arr - reconstructions), axis=1)
    ae_scores = np.clip(errors / (autoencoder_threshold * 2), 0.0, 1.0)

    # --- Train meta-learner ---
    meta_features = np.column_stack([sup_prob, ae_scores])
    meta_learner = LogisticRegression(random_state=42, max_iter=1000)
    meta_learner.fit(meta_features, y_val)

    ensemble_prob = meta_learner.predict_proba(meta_features)[:, 1]
    # Calibrate a business-aware threshold: maximize recall under a target precision.
    thresholds = np.linspace(0.05, 0.95, 91)
    best_threshold = 0.5
    best_recall = -1.0
    fallback_f1 = -1.0
    fallback_threshold = 0.5
    for threshold in thresholds:
        pred = (ensemble_prob >= threshold).astype(int)
        precision = precision_score(y_val, pred, zero_division=0)
        recall = recall_score(y_val, pred, zero_division=0)
        f1 = f1_score(y_val, pred, zero_division=0)

        if f1 > fallback_f1:
            fallback_f1 = f1
            fallback_threshold = float(threshold)

        if precision >= target_precision and recall > best_recall:
            best_recall = recall
            best_threshold = float(threshold)

    if best_recall < 0:
        best_threshold = fallback_threshold

    ensemble_pred = (ensemble_prob >= best_threshold).astype(int)

    # --- Evaluate ensemble ---
    metrics = {
        "ensemble_accuracy": accuracy_score(y_val, ensemble_pred),
        "ensemble_precision": precision_score(y_val, ensemble_pred, zero_division=0),
        "ensemble_recall": recall_score(y_val, ensemble_pred, zero_division=0),
        "ensemble_f1": f1_score(y_val, ensemble_pred, zero_division=0),
        "ensemble_auc_roc": roc_auc_score(y_val, ensemble_prob),
        "ensemble_decision_threshold": best_threshold,
        "ensemble_target_precision": float(target_precision),
    }

    logger.info("Ensemble validation metrics:")
    for k, v in metrics.items():
        logger.info("  %s: %.4f", k, v)

    logger.info(
        "Meta-learner weights: supervised=%.3f, autoencoder=%.3f",
        meta_learner.coef_[0][0],
        meta_learner.coef_[0][1],
    )

    # --- Build ensemble model ---
    ensemble = FraudEnsembleModel(
        supervised_model=supervised_model,
        autoencoder_model=autoencoder_model,
        autoencoder_threshold=autoencoder_threshold,
        meta_learner=meta_learner,
        feature_engineer=feature_engineer,
        feature_columns=feature_columns,
        decision_threshold=best_threshold,
    )

    return ensemble, meta_learner, metrics
