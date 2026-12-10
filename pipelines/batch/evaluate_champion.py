"""
Champion / Challenger Evaluation Module
=========================================
Compares a newly trained ensemble model against the current champion
in the MLflow Model Registry. Promotes the challenger if it outperforms
the champion on the primary metric (AUC-ROC).
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def evaluate_on_test_set(
    model: mlflow.pyfunc.PythonModel,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    prefix: str = "",
) -> Dict[str, float]:
    """
    Evaluate an ensemble model on a test set.

    Parameters
    ----------
    model : MLflow PythonModel or any model with a predict() method
        that returns a DataFrame with 'fraud_score' and 'predicted_label'.
    X_test : pd.DataFrame
        Test features (already transformed).
    y_test : pd.Series
        Test labels.
    prefix : str
        Prefix for metric keys (e.g., 'champion_' or 'challenger_').

    Returns
    -------
    Dict of metric name -> value.
    """
    # Get predictions
    if hasattr(model, "predict") and callable(model.predict):
        # For FraudEnsembleModel (direct call without context)
        try:
            preds = model.predict(None, X_test)
        except TypeError:
            preds = model.predict(X_test)
    else:
        raise ValueError("Model must have a predict method")

    y_prob = preds["fraud_score"].values
    y_pred = preds["predicted_label"].values

    metrics = {
        f"{prefix}accuracy": accuracy_score(y_test, y_pred),
        f"{prefix}precision": precision_score(y_test, y_pred, zero_division=0),
        f"{prefix}recall": recall_score(y_test, y_pred, zero_division=0),
        f"{prefix}f1": f1_score(y_test, y_pred, zero_division=0),
        f"{prefix}auc_roc": roc_auc_score(y_test, y_prob),
    }

    return metrics


def compare_champion_challenger(
    challenger_model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "fraud-ensemble",
    primary_metric: str = "auc_roc",
    improvement_threshold: float = 0.001,
) -> Tuple[Dict[str, float], bool, Optional[str]]:
    """
    Compare a challenger model against the current champion.

    Parameters
    ----------
    challenger_model : FraudEnsembleModel
        Newly trained challenger.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        Test labels.
    model_name : str
        Registered model name in MLflow.
    primary_metric : str
        Metric to use for comparison (without prefix).
    improvement_threshold : float
        Minimum improvement required to promote challenger.

    Returns
    -------
    (all_metrics, should_promote, champion_version) tuple.
    """
    client = MlflowClient()
    all_metrics = {}

    # --- Evaluate challenger ---
    challenger_metrics = evaluate_on_test_set(
        challenger_model, X_test, y_test, prefix="challenger_"
    )
    all_metrics.update(challenger_metrics)
    logger.info("Challenger metrics:")
    for k, v in challenger_metrics.items():
        logger.info("  %s: %.4f", k, v)

    # --- Check for existing champion ---
    champion_version = None
    try:
        # Try to load the production model
        champion_uri = f"models:/{model_name}/Production"
        champion = mlflow.pyfunc.load_model(champion_uri)

        # Get version info
        for mv in client.search_model_versions(f"name='{model_name}'"):
            if mv.current_stage == "Production":
                champion_version = mv.version
                break

        # Evaluate champion
        champion_metrics = evaluate_on_test_set(
            champion, X_test, y_test, prefix="champion_"
        )
        all_metrics.update(champion_metrics)
        logger.info("Champion (v%s) metrics:", champion_version)
        for k, v in champion_metrics.items():
            logger.info("  %s: %.4f", k, v)

        # --- Compare ---
        challenger_score = challenger_metrics[f"challenger_{primary_metric}"]
        champion_score = champion_metrics[f"champion_{primary_metric}"]
        improvement = challenger_score - champion_score

        logger.info(
            "Comparison on %s: challenger=%.4f, champion=%.4f, improvement=%.4f",
            primary_metric,
            challenger_score,
            champion_score,
            improvement,
        )

        should_promote = improvement > improvement_threshold
        if should_promote:
            logger.info(
                "Challenger WINS (improvement %.4f > threshold %.4f). Will promote.",
                improvement,
                improvement_threshold,
            )
        else:
            logger.info(
                "Champion WINS (improvement %.4f <= threshold %.4f). Keeping current champion.",
                improvement,
                improvement_threshold,
            )

    except Exception as e:
        logger.info("No existing champion found (%s). Challenger will be promoted as first champion.", e)
        should_promote = True

    return all_metrics, should_promote, champion_version


def promote_model(
    model_name: str,
    new_version: str,
    old_version: Optional[str] = None,
):
    """
    Promote a model version to Production stage.

    Parameters
    ----------
    model_name : str
        Registered model name.
    new_version : str
        Version to promote.
    old_version : str, optional
        Previous champion version to archive.
    """
    client = MlflowClient()

    # Archive old champion if exists
    if old_version:
        logger.info("Archiving old champion v%s...", old_version)
        client.transition_model_version_stage(
            name=model_name,
            version=old_version,
            stage="Archived",
        )

    # Promote new champion
    logger.info("Promoting v%s to Production...", new_version)
    client.transition_model_version_stage(
        name=model_name,
        version=new_version,
        stage="Production",
    )
    logger.info("Model %s v%s is now the Production champion.", model_name, new_version)
