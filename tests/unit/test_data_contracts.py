import pandas as pd

from common.data_contracts import sanitize_sentinel_values, validate_batch_dataframe


def make_valid_df():
    return pd.DataFrame(
        [
            {
                "fraud_bool": 0,
                "income": 0.5,
                "name_email_similarity": 0.4,
                "prev_address_months_count": -1,
                "current_address_months_count": 10,
                "customer_age": 40,
                "days_since_request": 1,
                "intended_balcon_amount": -5,
                "payment_type": "AA",
                "zip_count_4w": 100,
                "velocity_6h": 100.0,
                "velocity_24h": 2000.0,
                "velocity_4w": 3000.0,
                "bank_branch_count_8w": 10,
                "date_of_birth_distinct_emails_4w": 1,
                "employment_status": "CB",
                "credit_risk_score": 100,
                "email_is_free": 1,
                "housing_status": "BC",
                "phone_home_valid": 1,
                "phone_mobile_valid": 1,
                "bank_months_count": -1,
                "has_other_cards": 0,
                "proposed_credit_limit": 500.0,
                "foreign_request": 0,
                "source": "INTERNET",
                "session_length_in_minutes": -1,
                "device_os": "linux",
                "keep_alive_session": 1,
                "device_distinct_emails_8w": -1,
                "device_fraud_count": 0,
                "month": 0,
            }
        ]
    )


def test_validate_batch_dataframe_accepts_valid_row():
    df = make_valid_df()
    report = validate_batch_dataframe(df, strict=True, require_label=True)
    assert report.ok
    assert "fraud_prevalence" in report.stats


def test_sanitize_sentinel_values_converts_known_sentinels():
    df = make_valid_df()
    sanitized = sanitize_sentinel_values(df)
    assert pd.isna(sanitized.loc[0, "prev_address_months_count"])
    assert pd.isna(sanitized.loc[0, "intended_balcon_amount"])
    assert pd.isna(sanitized.loc[0, "session_length_in_minutes"])

