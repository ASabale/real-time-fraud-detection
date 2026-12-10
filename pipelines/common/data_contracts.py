"""
Data contracts and quality gates for fraud pipelines.

This module centralizes schema/range/domain checks so both batch training
and streaming inference enforce the same data expectations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

# Canonical raw schema columns (32)
RAW_COLUMNS: List[str] = [
    "fraud_bool",
    "income",
    "name_email_similarity",
    "prev_address_months_count",
    "current_address_months_count",
    "customer_age",
    "days_since_request",
    "intended_balcon_amount",
    "payment_type",
    "zip_count_4w",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "bank_branch_count_8w",
    "date_of_birth_distinct_emails_4w",
    "employment_status",
    "credit_risk_score",
    "email_is_free",
    "housing_status",
    "phone_home_valid",
    "phone_mobile_valid",
    "bank_months_count",
    "has_other_cards",
    "proposed_credit_limit",
    "foreign_request",
    "source",
    "session_length_in_minutes",
    "device_os",
    "keep_alive_session",
    "device_distinct_emails_8w",
    "device_fraud_count",
    "month",
]

# Numeric range contracts from BAF datasheet.
# Note: some columns use sentinel values to represent missingness.
NUMERIC_RANGES: Dict[str, Tuple[float, float]] = {
    "fraud_bool": (0, 1),
    "income": (0.1, 0.9),
    "name_email_similarity": (0.0, 1.0),
    "prev_address_months_count": (-1, 380),
    "current_address_months_count": (-1, 429),
    "customer_age": (10, 90),
    "days_since_request": (0, 79),
    "intended_balcon_amount": (-16, 114),  # negatives are sentinel missing values
    "zip_count_4w": (1, 6830),
    "velocity_6h": (-175, 16818),
    "velocity_24h": (1297, 9586),
    "velocity_4w": (2825, 7020),
    "bank_branch_count_8w": (0, 2404),
    "date_of_birth_distinct_emails_4w": (0, 39),
    "credit_risk_score": (-191, 389),
    "email_is_free": (0, 1),
    "phone_home_valid": (0, 1),
    "phone_mobile_valid": (0, 1),
    "bank_months_count": (-1, 32),
    "has_other_cards": (0, 1),
    "proposed_credit_limit": (200, 2000),
    "foreign_request": (0, 1),
    "session_length_in_minutes": (-1, 107),
    "keep_alive_session": (0, 1),
    "device_distinct_emails_8w": (-1, 2),
    "device_fraud_count": (0, 1),
    "month": (0, 7),
}

SENTINEL_MISSING_RULES: Dict[str, str] = {
    "prev_address_months_count": "-1 means missing",
    "current_address_months_count": "-1 means missing",
    "bank_months_count": "-1 means missing",
    "session_length_in_minutes": "-1 means missing",
    "device_distinct_emails_8w": "-1 means missing",
    "intended_balcon_amount": "negative values mean missing",
}

SOURCE_ALLOWED = {"INTERNET", "TELEAPP"}
DEVICE_OS_ALLOWED = {"linux", "macintosh", "other", "windows", "x11"}


@dataclass
class ContractReport:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_multiline(self) -> str:
        lines: List[str] = []
        if self.errors:
            lines.append("Errors:")
            lines.extend([f"  - {e}" for e in self.errors])
        if self.warnings:
            lines.append("Warnings:")
            lines.extend([f"  - {w}" for w in self.warnings])
        if self.stats:
            lines.append("Stats:")
            for key, value in sorted(self.stats.items()):
                lines.append(f"  - {key}: {value}")
        return "\n".join(lines) if lines else "No issues."


def sanitize_sentinel_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace known sentinel missing values with pandas NA.

    This keeps quality checks explicit while allowing downstream transforms
    (e.g., power transforms) to handle missingness consistently.
    """
    df = df.copy()
    for col in [
        "prev_address_months_count",
        "current_address_months_count",
        "bank_months_count",
        "session_length_in_minutes",
        "device_distinct_emails_8w",
    ]:
        if col in df.columns:
            df.loc[df[col] == -1, col] = pd.NA

    if "intended_balcon_amount" in df.columns:
        df.loc[df["intended_balcon_amount"] < 0, "intended_balcon_amount"] = pd.NA

    return df


def _missing_required_columns(df_columns: Iterable[str]) -> List[str]:
    col_set = set(df_columns)
    return [c for c in RAW_COLUMNS if c not in col_set]


def _validate_range(df: pd.DataFrame, report: ContractReport, col: str, lo: float, hi: float):
    if col not in df.columns:
        return
    series = pd.to_numeric(df[col], errors="coerce")
    invalid = series[(series.notna()) & ((series < lo) | (series > hi))]
    if len(invalid) > 0:
        report.errors.append(
            f"{col}: {len(invalid)} rows outside allowed range [{lo}, {hi}]"
        )


def _validate_domain(df: pd.DataFrame, report: ContractReport):
    if "source" in df.columns:
        invalid = set(df["source"].dropna().astype(str).unique()) - SOURCE_ALLOWED
        if invalid:
            report.errors.append(f"source: unexpected values {sorted(invalid)}")

    if "device_os" in df.columns:
        invalid = set(df["device_os"].dropna().astype(str).str.lower().unique()) - DEVICE_OS_ALLOWED
        if invalid:
            report.errors.append(f"device_os: unexpected values {sorted(invalid)}")


def _validate_month_coverage(df: pd.DataFrame, report: ContractReport):
    if "month" not in df.columns:
        return
    months = sorted(df["month"].dropna().astype(int).unique().tolist())
    if not months:
        report.errors.append("month: no non-null values")
        return
    contiguous = list(range(months[0], months[-1] + 1))
    if months != contiguous:
        report.warnings.append(f"month: non-contiguous coverage {months}")
    report.stats["month_min"] = months[0]
    report.stats["month_max"] = months[-1]
    report.stats["month_unique_count"] = len(months)


def _validate_fraud_prevalence(df: pd.DataFrame, report: ContractReport):
    if "fraud_bool" not in df.columns:
        report.warnings.append("fraud_bool missing; prevalence checks skipped")
        return
    fraud_series = pd.to_numeric(df["fraud_bool"], errors="coerce")
    if fraud_series.notna().sum() == 0:
        report.errors.append("fraud_bool: all values are null/invalid")
        return
    prevalence = float(fraud_series.mean())
    report.stats["fraud_prevalence"] = round(prevalence, 6)
    if prevalence < 0.001 or prevalence > 0.5:
        report.warnings.append(
            f"fraud prevalence {prevalence:.4f} looks unusual for this dataset"
        )


def _collect_sentinel_rates(df: pd.DataFrame, report: ContractReport):
    if "prev_address_months_count" in df.columns:
        report.stats["sentinel_prev_address_months_count_rate"] = round(
            float((df["prev_address_months_count"] == -1).mean()), 6
        )
    if "current_address_months_count" in df.columns:
        report.stats["sentinel_current_address_months_count_rate"] = round(
            float((df["current_address_months_count"] == -1).mean()), 6
        )
    if "bank_months_count" in df.columns:
        report.stats["sentinel_bank_months_count_rate"] = round(
            float((df["bank_months_count"] == -1).mean()), 6
        )
    if "session_length_in_minutes" in df.columns:
        report.stats["sentinel_session_length_in_minutes_rate"] = round(
            float((df["session_length_in_minutes"] == -1).mean()), 6
        )
    if "device_distinct_emails_8w" in df.columns:
        report.stats["sentinel_device_distinct_emails_8w_rate"] = round(
            float((df["device_distinct_emails_8w"] == -1).mean()), 6
        )
    if "intended_balcon_amount" in df.columns:
        report.stats["sentinel_intended_balcon_amount_negative_rate"] = round(
            float((pd.to_numeric(df["intended_balcon_amount"], errors="coerce") < 0).mean()),
            6,
        )


def validate_batch_dataframe(
    df: pd.DataFrame,
    strict: bool = True,
    require_label: bool = True,
) -> ContractReport:
    """
    Validate raw batch dataframe against data contract.

    Parameters
    ----------
    df : pd.DataFrame
        Input data in raw fraud schema.
    strict : bool
        If True, raises ValueError when errors are found.
    require_label : bool
        If False, allows missing/empty `fraud_bool` for inference-like datasets.
    """
    report = ContractReport()

    missing_cols = _missing_required_columns(df.columns)
    if not require_label:
        missing_cols = [c for c in missing_cols if c != "fraud_bool"]

    if missing_cols:
        report.errors.append(f"Missing required columns: {missing_cols}")

    for col, (lo, hi) in NUMERIC_RANGES.items():
        if not require_label and col == "fraud_bool":
            continue
        _validate_range(df, report, col, lo, hi)

    _validate_domain(df, report)
    _validate_month_coverage(df, report)
    _collect_sentinel_rates(df, report)
    _validate_fraud_prevalence(df, report)

    if strict and report.errors:
        raise ValueError("Batch data contract validation failed:\n" + report.to_multiline())
    return report


def validate_stream_spark_dataframe(
    spark_df,
    strict: bool = False,
    require_label: bool = False,
) -> ContractReport:
    """
    Validate a Spark micro-batch dataframe with lightweight checks.
    """
    # Keep imports local so batch-only contexts do not require pyspark.
    from pyspark.sql.functions import col, count, lit, sum as spark_sum, when

    report = ContractReport()
    columns = spark_df.columns

    missing_cols = _missing_required_columns(columns)
    if not require_label:
        missing_cols = [c for c in missing_cols if c != "fraud_bool"]
    if missing_cols:
        report.errors.append(f"Missing required columns: {missing_cols}")

    agg_exprs = []
    for col_name, (lo, hi) in NUMERIC_RANGES.items():
        if (not require_label) and col_name == "fraud_bool":
            continue
        if col_name in columns:
            agg_exprs.append(
                spark_sum(
                    when(
                        col(col_name).isNotNull() & ((col(col_name) < lit(lo)) | (col(col_name) > lit(hi))),
                        lit(1),
                    ).otherwise(lit(0))
                ).alias(f"invalid_{col_name}")
            )

    if "source" in columns:
        agg_exprs.append(
            spark_sum(
                when(
                    col("source").isNotNull() & (~col("source").isin(list(SOURCE_ALLOWED))),
                    lit(1),
                ).otherwise(lit(0))
            ).alias("invalid_source_domain")
        )
    if "device_os" in columns:
        agg_exprs.append(
            spark_sum(
                when(
                    col("device_os").isNotNull()
                    & (~col("device_os").isin([x for x in DEVICE_OS_ALLOWED])),
                    lit(1),
                ).otherwise(lit(0))
            ).alias("invalid_device_os_domain")
        )

    if agg_exprs:
        row = spark_df.agg(*agg_exprs, count(lit(1)).alias("row_count")).collect()[0].asDict()
        report.stats["row_count"] = float(row.get("row_count", 0))
        for key, value in row.items():
            if key.startswith("invalid_") and value:
                report.errors.append(f"{key}: {int(value)} rows")
                report.stats[key] = float(value)

    if strict and report.errors:
        raise ValueError("Stream data contract validation failed:\n" + report.to_multiline())

    return report
