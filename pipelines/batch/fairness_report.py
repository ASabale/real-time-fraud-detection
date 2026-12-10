"""
Fairness slice reporting for fraud model outputs.

This module provides lightweight group-wise metrics to support governance and
demo transparency for sensitive/protected-proxy attributes.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score


def _safe_rate(mask: pd.Series) -> float:
    if len(mask) == 0:
        return 0.0
    return float(mask.mean())


def _group_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    y_score: pd.Series,
) -> Dict[str, float]:
    positives = y_true == 1
    negatives = y_true == 0
    pred_positive = y_pred == 1

    tpr = _safe_rate((pred_positive & positives)[positives]) if positives.any() else 0.0
    fpr = _safe_rate((pred_positive & negatives)[negatives]) if negatives.any() else 0.0
    return {
        "count": int(len(y_true)),
        "fraud_prevalence": float(y_true.mean()) if len(y_true) else 0.0,
        "predicted_positive_rate": float(y_pred.mean()) if len(y_pred) else 0.0,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "tpr": float(tpr),
        "fpr": float(fpr),
        "score_mean": float(y_score.mean()) if len(y_score) else 0.0,
    }


def _build_group_series(df: pd.DataFrame, group_col: str) -> pd.Series:
    if group_col == "age_group":
        age = pd.to_numeric(df["customer_age"], errors="coerce")
        return pd.Series(np.where(age >= 50, "age_ge_50", "age_lt_50"), index=df.index)
    if group_col == "income_group":
        income = pd.to_numeric(df["income"], errors="coerce")
        return pd.Series(
            np.where(income >= 0.5, "income_ge_0_5", "income_lt_0_5"),
            index=df.index,
        )
    if group_col in df.columns:
        return df[group_col].astype(str).fillna("unknown")
    raise ValueError(f"Unsupported group column '{group_col}'")


def generate_fairness_report(
    model,
    raw_df: pd.DataFrame,
    target_col: str = "fraud_bool",
    group_columns: List[str] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Compute group-wise fairness slices using model predictions.
    """
    if target_col not in raw_df.columns:
        raise ValueError(f"'{target_col}' column required for fairness report.")

    groups = group_columns or ["age_group", "income_group", "employment_status"]
    features = raw_df.drop(columns=[target_col])
    preds = model.predict(None, features)

    y_true = pd.to_numeric(raw_df[target_col], errors="coerce").fillna(0).astype(int)
    y_pred = pd.to_numeric(preds["predicted_label"], errors="coerce").fillna(0).astype(int)
    y_score = pd.to_numeric(preds["fraud_score"], errors="coerce").fillna(0.0)
    # Keep all series on the same index so boolean masks remain alignable.
    y_pred.index = raw_df.index
    y_score.index = raw_df.index

    rows: List[Dict[str, float]] = []
    disparity_summary: Dict[str, float] = {}

    for group_name in groups:
        group_series = _build_group_series(raw_df, group_name)
        for value in sorted(group_series.dropna().unique().tolist()):
            idx = group_series == value
            metrics = _group_metrics(y_true[idx], y_pred[idx], y_score[idx])
            rows.append(
                {
                    "group_name": group_name,
                    "group_value": value,
                    **metrics,
                }
            )

        group_df = pd.DataFrame([r for r in rows if r["group_name"] == group_name])
        if not group_df.empty:
            disparity_summary[f"{group_name}_tpr_gap"] = float(
                group_df["tpr"].max() - group_df["tpr"].min()
            )
            disparity_summary[f"{group_name}_fpr_gap"] = float(
                group_df["fpr"].max() - group_df["fpr"].min()
            )
            disparity_summary[f"{group_name}_precision_gap"] = float(
                group_df["precision"].max() - group_df["precision"].min()
            )

    return pd.DataFrame(rows), disparity_summary

