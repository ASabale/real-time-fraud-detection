"""
Feature Engineering Module
===========================
Shared feature transformations used by both the batch training pipeline
and the real-time inference pipeline, ensuring training-serving consistency.

Transforms:
  - Categorical encoding (payment_type, employment_status, housing_status, device_os, source)
  - Yeo-Johnson power transform on skewed numerical features
  - Feature selection (drop low-importance columns)
"""

import os
import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, PowerTransformer
import joblib

try:
    from common.data_contracts import sanitize_sentinel_values
except Exception:  # pragma: no cover - fallback for standalone execution
    def sanitize_sentinel_values(df: pd.DataFrame) -> pd.DataFrame:
        return df

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------

# Target column
TARGET_COL = "fraud_bool"

# Categorical columns to encode
CATEGORICAL_COLS = [
    "payment_type",
    "employment_status",
    "housing_status",
    "device_os",
    "source",
]

# Numerical columns to apply Yeo-Johnson transform
SKEWED_NUMERICAL_COLS = [
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "credit_risk_score",
    "bank_months_count",
    "proposed_credit_limit",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
    "device_fraud_count",
    "month",
]

# Binary / already-encoded columns (no transform needed)
BINARY_COLS = [
    "email_is_free",
    "phone_home_valid",
    "phone_mobile_valid",
    "has_other_cards",
    "foreign_request",
    "keep_alive_session",
]

# All feature columns (order matters for model input)
ALL_FEATURE_COLS = SKEWED_NUMERICAL_COLS + BINARY_COLS + CATEGORICAL_COLS


# ---------------------------------------------------------------------------
# Feature Engineering Pipeline
# ---------------------------------------------------------------------------
class FeatureEngineer:
    """
    Encapsulates all feature transforms so they can be fitted on training
    data and applied consistently during inference.
    """

    def __init__(self):
        self.label_encoders: dict = {}
        self.power_transformer: Optional[PowerTransformer] = None
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        """
        Fit transformers on training data.

        Parameters
        ----------
        df : pd.DataFrame
            Training DataFrame with all raw feature columns.

        Returns
        -------
        self
        """
        logger.info("Fitting feature engineering pipeline on %d rows", len(df))
        df = sanitize_sentinel_values(df)

        # --- Categorical encoding ---
        for col in CATEGORICAL_COLS:
            if col in df.columns:
                le = LabelEncoder()
                le.fit(df[col].astype(str))
                self.label_encoders[col] = le

        # --- Yeo-Johnson power transform ---
        available_skewed = [c for c in SKEWED_NUMERICAL_COLS if c in df.columns]
        if available_skewed:
            self.power_transformer = PowerTransformer(method="yeo-johnson", standardize=True)
            self.power_transformer.fit(df[available_skewed].fillna(0))

        self._is_fitted = True
        logger.info("Feature engineering pipeline fitted successfully.")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted transforms to a DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Raw DataFrame to transform.

        Returns
        -------
        pd.DataFrame
            Transformed DataFrame with encoded categoricals and scaled numericals.
        """
        if not self._is_fitted:
            raise RuntimeError("FeatureEngineer must be fitted before transform.")

        df = sanitize_sentinel_values(df)
        df = df.copy()

        # --- Categorical encoding ---
        for col, le in self.label_encoders.items():
            if col in df.columns:
                # Handle unseen categories gracefully
                df[col] = df[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )

        # --- Yeo-Johnson power transform ---
        available_skewed = [c for c in SKEWED_NUMERICAL_COLS if c in df.columns]
        if self.power_transformer is not None and available_skewed:
            df[available_skewed] = self.power_transformer.transform(
                df[available_skewed].fillna(0)
            )

        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit and transform in one step."""
        return self.fit(df).transform(df)

    def get_feature_columns(self) -> List[str]:
        """Return the ordered list of feature column names for model input."""
        return [c for c in ALL_FEATURE_COLS if c != TARGET_COL]

    def save(self, path: str):
        """Save the fitted pipeline to disk."""
        joblib.dump(
            {
                "label_encoders": self.label_encoders,
                "power_transformer": self.power_transformer,
            },
            path,
        )
        logger.info("Feature engineering pipeline saved to %s", path)

    def load(self, path: str) -> "FeatureEngineer":
        """Load a previously fitted pipeline from disk."""
        data = joblib.load(path)
        self.label_encoders = data["label_encoders"]
        self.power_transformer = data["power_transformer"]
        self._is_fitted = True
        logger.info("Feature engineering pipeline loaded from %s", path)
        return self


def prepare_features_and_target(
    df: pd.DataFrame,
    fe: FeatureEngineer,
    fit: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Convenience function: apply feature engineering and split into X, y.

    Parameters
    ----------
    df : pd.DataFrame
        Raw data.
    fe : FeatureEngineer
        Feature engineering pipeline (will be fitted if fit=True).
    fit : bool
        If True, fit the pipeline on this data first.

    Returns
    -------
    (X, y) where y is None if TARGET_COL is not in df.
    """
    if fit:
        transformed = fe.fit_transform(df)
    else:
        transformed = fe.transform(df)

    feature_cols = fe.get_feature_columns()
    available_cols = [c for c in feature_cols if c in transformed.columns]
    X = transformed[available_cols]

    y = None
    if TARGET_COL in transformed.columns:
        y = transformed[TARGET_COL]

    return X, y
