"""
Training Pipeline Orchestrator
================================
Single entry point that runs the full batch training pipeline:

  1. Load labeled data (from CSV or Iceberg)
  2. Stratified split: Train / Validation / Dev-Test / Test
  3. Fit feature engineering pipeline
  4. Train supervised model (XGBoost) with SMOTE
  5. Train autoencoder on normal transactions
  6. Build ensemble (meta-learner on validation scores)
  7. Evaluate on Dev-Test set (sanity check)
  8. Retrain on Train+Val combined
  9. Final evaluation on Test set
  10. Register ensemble in MLflow, run champion/challenger comparison
  11. Log metrics to MLflow

Usage (inside spark-iceberg container):
  python /home/iceberg/pipelines/batch/run_training.py

Or from host:
  docker exec -it spark-iceberg python /home/iceberg/pipelines/batch/run_training.py
"""

import os
import sys
import shutil
import logging
import datetime
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
import mlflow
import mlflow.pyfunc
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split

# Add pipelines directory to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from feature_engineering import (
    FeatureEngineer,
    TARGET_COL,
    prepare_features_and_target,
)
from temporal_split import temporal_split, TemporalSplitConfig
from fairness_report import generate_fairness_report
from train_supervised import train_supervised_model, retrain_on_combined
from train_autoencoder import train_autoencoder
from build_ensemble import build_and_evaluate_ensemble, FraudEnsembleModel
from evaluate_champion import (
    compare_champion_challenger,
    promote_model,
    evaluate_on_test_set,
)
from common.data_contracts import validate_batch_dataframe
from common.structured_logging import log_event

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT_NAME", "fraud-detection")
MODEL_NAME = os.getenv("ENSEMBLE_MODEL_NAME", "fraud-ensemble")
DATA_PATH = os.getenv("TRAINING_DATA_PATH", "/home/iceberg/data/data.csv")
TARGET_PRECISION = float(os.getenv("TARGET_PRECISION", "0.80"))

# Split ratios
TRAIN_RATIO = 0.60
VAL_RATIO = 0.15
DEV_TEST_RATIO = 0.10
TEST_RATIO = 0.15  # 1 - TRAIN - VAL - DEV_TEST


def load_data(data_path: str) -> pd.DataFrame:
    """Load labeled fraud data from CSV."""
    logger.info("Loading data from %s ...", data_path)

    if not os.path.isfile(data_path):
        logger.error("Data file not found: %s", data_path)
        sys.exit(1)

    df = pd.read_csv(data_path)
    logger.info("Loaded %d rows x %d columns", len(df), len(df.columns))

    if TARGET_COL not in df.columns:
        logger.error("Missing target column '%s' in data.", TARGET_COL)
        sys.exit(1)

    fraud_rate = df[TARGET_COL].mean()
    logger.info("Fraud rate: %.4f (%d fraud / %d total)", fraud_rate, df[TARGET_COL].sum(), len(df))
    contract_report = validate_batch_dataframe(df, strict=True, require_label=True)
    logger.info("Dataset contract stats: %s", contract_report.stats)

    return df


def _parse_months(value: str) -> list[int]:
    if not value:
        return []
    return [int(v.strip()) for v in value.split(",") if v.strip()]


def temporal_or_fallback_split(df: pd.DataFrame) -> tuple:
    """
    Prefer month-based temporal split. Fallback to stratified split if needed.
    """
    if "month" in df.columns:
        cfg = TemporalSplitConfig(
            month_col="month",
            train_months=_parse_months(os.getenv("TRAIN_MONTHS", "")) or None,
            val_months=_parse_months(os.getenv("VAL_MONTHS", "")) or None,
            dev_test_months=_parse_months(os.getenv("DEV_TEST_MONTHS", "")) or None,
            test_months=_parse_months(os.getenv("TEST_MONTHS", "")) or None,
        )
        train_df, val_df, dev_test_df, test_df, windows = temporal_split(df, config=cfg)
        logger.info("Temporal split windows: %s", windows)
        return train_df, val_df, dev_test_df, test_df, windows

    logger.warning("No 'month' column found, falling back to stratified random split.")
    remaining, test_df = train_test_split(
        df,
        test_size=TEST_RATIO,
        random_state=42,
        stratify=df[TARGET_COL],
    )
    dev_test_ratio_adjusted = DEV_TEST_RATIO / (1 - TEST_RATIO)
    remaining2, dev_test_df = train_test_split(
        remaining,
        test_size=dev_test_ratio_adjusted,
        random_state=42,
        stratify=remaining[TARGET_COL],
    )
    val_ratio_adjusted = VAL_RATIO / (1 - TEST_RATIO - DEV_TEST_RATIO)
    train_df, val_df = train_test_split(
        remaining2,
        test_size=val_ratio_adjusted,
        random_state=42,
        stratify=remaining2[TARGET_COL],
    )
    windows = {"train": [], "val": [], "dev_test": [], "test": []}
    return train_df, val_df, dev_test_df, test_df, windows


def run_pipeline():
    """Execute the full training pipeline."""
    logger.info("=" * 70)
    logger.info("FRAUD DETECTION - BATCH TRAINING PIPELINE")
    logger.info("=" * 70)

    run_context_id = str(uuid.uuid4())
    logger.info("run_context_id=%s", run_context_id)
    log_event(logger, "training_run_start", run_context_id=run_context_id, model_name=MODEL_NAME)

    # --- Setup MLflow ---
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    client = MlflowClient()

    # --- Load and split data ---
    df = load_data(DATA_PATH)
    train_df, val_df, dev_test_df, test_df, windows = temporal_or_fallback_split(df)
    for split_name, split_df in (
        ("train", train_df),
        ("val", val_df),
        ("dev_test", dev_test_df),
        ("test", test_df),
    ):
        report = validate_batch_dataframe(split_df, strict=True, require_label=True)
        logger.info("%s contract stats: %s", split_name, report.stats)

    logger.info("Split sizes:")
    logger.info("  Train:    %d (%.1f%%)", len(train_df), 100 * len(train_df) / len(df))
    logger.info("  Val:      %d (%.1f%%)", len(val_df), 100 * len(val_df) / len(df))
    logger.info("  Dev-Test: %d (%.1f%%)", len(dev_test_df), 100 * len(dev_test_df) / len(df))
    logger.info("  Test:     %d (%.1f%%)", len(test_df), 100 * len(test_df) / len(df))
    log_event(
        logger,
        "split_complete",
        run_context_id=run_context_id,
        train_rows=len(train_df),
        val_rows=len(val_df),
        dev_test_rows=len(dev_test_df),
        test_rows=len(test_df),
        split_windows=windows,
    )

    with mlflow.start_run(run_name=f"training_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
        run_id = run.info.run_id
        logger.info("MLflow run ID: %s", run_id)

        # Log data info
        mlflow.log_params({
            "run_context_id": run_context_id,
            "data_path": DATA_PATH,
            "total_rows": len(df),
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "dev_test_rows": len(dev_test_df),
            "test_rows": len(test_df),
            "fraud_rate": df[TARGET_COL].mean(),
            "target_precision": TARGET_PRECISION,
            "split_train_months": ",".join(str(x) for x in windows["train"]),
            "split_val_months": ",".join(str(x) for x in windows["val"]),
            "split_dev_test_months": ",".join(str(x) for x in windows["dev_test"]),
            "split_test_months": ",".join(str(x) for x in windows["test"]),
        })

        # ============================================================
        # Step 1: Feature Engineering
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 1: Feature Engineering")
        logger.info("=" * 50)

        fe = FeatureEngineer()
        X_train, y_train = prepare_features_and_target(train_df, fe, fit=True)
        X_val, y_val = prepare_features_and_target(val_df, fe, fit=False)
        X_dev_test, y_dev_test = prepare_features_and_target(dev_test_df, fe, fit=False)
        X_test, y_test = prepare_features_and_target(test_df, fe, fit=False)

        feature_columns = fe.get_feature_columns()
        # Ensure we only use columns that exist
        feature_columns = [c for c in feature_columns if c in X_train.columns]

        X_train = X_train[feature_columns]
        X_val = X_val[feature_columns]
        X_dev_test = X_dev_test[feature_columns]
        X_test = X_test[feature_columns]

        # Save feature engineering pipeline
        fe_path = "/tmp/feature_engineer.joblib"
        fe.save(fe_path)
        mlflow.log_artifact(fe_path)

        # ============================================================
        # Step 2: Train Supervised Model (XGBoost)
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 2: Train Supervised Model (XGBoost)")
        logger.info("=" * 50)

        sup_model, sup_metrics = train_supervised_model(
            X_train, y_train, X_val, y_val, apply_smote=True
        )
        mlflow.log_metrics(sup_metrics)

        # ============================================================
        # Step 3: Train Autoencoder
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 3: Train Autoencoder")
        logger.info("=" * 50)

        ae_model, ae_threshold, ae_metrics = train_autoencoder(
            X_train, y_train, X_val, y_val, epochs=50, batch_size=256
        )
        mlflow.log_metrics(ae_metrics)

        # ============================================================
        # Step 4: Build Ensemble
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 4: Build Ensemble (Meta-Learner)")
        logger.info("=" * 50)

        ensemble, meta_learner, ens_metrics = build_and_evaluate_ensemble(
            supervised_model=sup_model,
            autoencoder_model=ae_model,
            autoencoder_threshold=ae_threshold,
            feature_engineer=fe,
            feature_columns=feature_columns,
            X_val=X_val,
            y_val=y_val,
            target_precision=TARGET_PRECISION,
        )
        mlflow.log_metrics(ens_metrics)

        # ============================================================
        # Step 5: Sanity Check on Dev-Test Set
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 5: Sanity Check on Dev-Test Set")
        logger.info("=" * 50)

        dev_test_metrics = evaluate_on_test_set(
            ensemble, X_dev_test, y_dev_test, prefix="dev_test_"
        )
        mlflow.log_metrics(dev_test_metrics)
        logger.info("Dev-Test metrics:")
        for k, v in dev_test_metrics.items():
            logger.info("  %s: %.4f", k, v)

        # ============================================================
        # Step 6: Retrain on Train + Validation (Step 2 of philosophy)
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 6: Retrain on Train + Validation Combined")
        logger.info("=" * 50)

        # Get XGBoost params from tuned model
        sup_params = sup_model.get_params()
        sup_model_final = retrain_on_combined(
            model_params=sup_params,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            apply_smote=True,
        )

        # Rebuild ensemble with retrained supervised model
        # (autoencoder stays the same - it was trained on normal data)
        ensemble_final = FraudEnsembleModel(
            supervised_model=sup_model_final,
            autoencoder_model=ae_model,
            autoencoder_threshold=ae_threshold,
            meta_learner=meta_learner,
            feature_engineer=fe,
            feature_columns=feature_columns,
        )

        # ============================================================
        # Step 7: Final Evaluation on Test Set
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 7: Final Evaluation on Test Set")
        logger.info("=" * 50)

        test_metrics = evaluate_on_test_set(
            ensemble_final, X_test, y_test, prefix="test_"
        )
        mlflow.log_metrics(test_metrics)
        logger.info("FINAL Test Set metrics:")
        for k, v in test_metrics.items():
            logger.info("  %s: %.4f", k, v)

        # ============================================================
        # Step 7b: Fairness Slice Report
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 7b: Fairness Slice Report")
        logger.info("=" * 50)
        fairness_df, fairness_summary = generate_fairness_report(
            model=ensemble_final,
            raw_df=test_df,
            target_col=TARGET_COL,
        )
        fairness_path = "/tmp/fairness_report_test.csv"
        fairness_df.to_csv(fairness_path, index=False)
        mlflow.log_artifact(fairness_path)
        if fairness_summary:
            mlflow.log_metrics({f"fairness_{k}": v for k, v in fairness_summary.items()})
        logger.info("Fairness summary: %s", fairness_summary)
        log_event(logger, "fairness_summary", run_context_id=run_context_id, **fairness_summary)

        # ============================================================
        # Step 8: Register Model in MLflow
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 8: Register Model in MLflow")
        logger.info("=" * 50)

        # Log model artifact first, then register explicitly.
        # This avoids API-version-specific behavior in newer MLflow clients.
        local_model_dir = "/tmp/ensemble_model"
        shutil.rmtree(local_model_dir, ignore_errors=True)
        mlflow.pyfunc.save_model(
            path=local_model_dir,
            python_model=ensemble_final,
        )
        mlflow.log_artifacts(local_model_dir, artifact_path="ensemble_model")

        try:
            client.get_registered_model(MODEL_NAME)
        except Exception:
            client.create_registered_model(MODEL_NAME)

        model_source = f"runs:/{run_id}/ensemble_model"
        created_version = client.create_model_version(
            name=MODEL_NAME,
            source=model_source,
            run_id=run_id,
        )
        model_version = created_version.version

        logger.info("Registered model '%s' version %s", MODEL_NAME, model_version)

        # ============================================================
        # Step 9: Champion / Challenger Comparison
        # ============================================================
        logger.info("\n" + "=" * 50)
        logger.info("STEP 9: Champion / Challenger Comparison")
        logger.info("=" * 50)

        comparison_metrics, should_promote, old_champion_version = (
            compare_champion_challenger(
                challenger_model=ensemble_final,
                X_test=X_test,
                y_test=y_test,
                model_name=MODEL_NAME,
                primary_metric="auc_roc",
            )
        )
        mlflow.log_metrics(comparison_metrics)

        if should_promote and model_version:
            promote_model(
                model_name=MODEL_NAME,
                new_version=model_version,
                old_version=old_champion_version,
            )
            mlflow.log_param("promoted", True)
        else:
            mlflow.log_param("promoted", False)

        # ============================================================
        # Summary
        # ============================================================
        logger.info("\n" + "=" * 70)
        logger.info("TRAINING PIPELINE COMPLETE")
        logger.info("=" * 70)
        logger.info("MLflow Run ID: %s", run_id)
        logger.info("Model: %s v%s", MODEL_NAME, model_version)
        logger.info("Promoted: %s", should_promote)
        logger.info("Test AUC-ROC: %.4f", test_metrics.get("test_auc_roc", 0))
        logger.info("Test F1: %.4f", test_metrics.get("test_f1", 0))
        logger.info("Decision threshold: %.4f", ens_metrics.get("ensemble_decision_threshold", 0.5))
        log_event(
            logger,
            "training_run_complete",
            run_context_id=run_context_id,
            promoted=bool(should_promote),
            test_auc=float(test_metrics.get("test_auc_roc", 0)),
            test_f1=float(test_metrics.get("test_f1", 0)),
            decision_threshold=float(ens_metrics.get("ensemble_decision_threshold", 0.5)),
        )


if __name__ == "__main__":
    run_pipeline()
