"""
Temporal split utilities for fraud model training.

Uses month-based windows to avoid leakage from future periods into training.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd


@dataclass
class TemporalSplitConfig:
    month_col: str = "month"
    train_months: Optional[List[int]] = None
    val_months: Optional[List[int]] = None
    dev_test_months: Optional[List[int]] = None
    test_months: Optional[List[int]] = None


def infer_month_windows(months: List[int]) -> Dict[str, List[int]]:
    """
    Infer default temporal windows from sorted unique months.
    """
    if len(months) < 4:
        raise ValueError(
            f"Need at least 4 unique months for temporal split, got {len(months)}: {months}"
        )

    return {
        "train": months[:-3],
        "val": [months[-3]],
        "dev_test": [months[-2]],
        "test": [months[-1]],
    }


def _ensure_disjoint(windows: Dict[str, List[int]]):
    seen = set()
    for key in ("train", "val", "dev_test", "test"):
        for month in windows[key]:
            if month in seen:
                raise ValueError(f"Month {month} appears in multiple temporal windows.")
            seen.add(month)


def temporal_split(
    df: pd.DataFrame,
    config: Optional[TemporalSplitConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, List[int]]]:
    """
    Split data by month into train/val/dev-test/test windows.
    """
    cfg = config or TemporalSplitConfig()
    month_col = cfg.month_col
    if month_col not in df.columns:
        raise ValueError(f"Temporal split requires '{month_col}' column.")

    months = sorted(df[month_col].dropna().astype(int).unique().tolist())
    if not months:
        raise ValueError("No month values found for temporal split.")

    if cfg.train_months and cfg.val_months and cfg.dev_test_months and cfg.test_months:
        windows = {
            "train": sorted([int(m) for m in cfg.train_months]),
            "val": sorted([int(m) for m in cfg.val_months]),
            "dev_test": sorted([int(m) for m in cfg.dev_test_months]),
            "test": sorted([int(m) for m in cfg.test_months]),
        }
    else:
        windows = infer_month_windows(months)

    _ensure_disjoint(windows)

    missing_from_data = set(
        windows["train"] + windows["val"] + windows["dev_test"] + windows["test"]
    ) - set(months)
    if missing_from_data:
        raise ValueError(f"Temporal split references missing months: {sorted(missing_from_data)}")

    train_df = df[df[month_col].isin(windows["train"])].copy()
    val_df = df[df[month_col].isin(windows["val"])].copy()
    dev_test_df = df[df[month_col].isin(windows["dev_test"])].copy()
    test_df = df[df[month_col].isin(windows["test"])].copy()

    for name, split_df in (
        ("train", train_df),
        ("val", val_df),
        ("dev_test", dev_test_df),
        ("test", test_df),
    ):
        if split_df.empty:
            raise ValueError(f"Temporal split produced empty {name} set.")

    return train_df, val_df, dev_test_df, test_df, windows

