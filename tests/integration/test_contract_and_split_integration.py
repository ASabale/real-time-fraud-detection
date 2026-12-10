import pandas as pd

from common.data_contracts import validate_batch_dataframe
from batch.temporal_split import temporal_split


def test_contract_then_temporal_split_pipeline():
    rows = []
    for month in range(8):
        for i in range(5):
            rows.append(
                {
                    "fraud_bool": 1 if i == 0 else 0,
                    "income": 0.5,
                    "name_email_similarity": 0.4,
                    "prev_address_months_count": -1,
                    "current_address_months_count": 10,
                    "customer_age": 40,
                    "days_since_request": 1,
                    "intended_balcon_amount": 10.0,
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
                    "bank_months_count": 1,
                    "has_other_cards": 0,
                    "proposed_credit_limit": 500.0,
                    "foreign_request": 0,
                    "source": "INTERNET",
                    "session_length_in_minutes": 12.0,
                    "device_os": "linux",
                    "keep_alive_session": 1,
                    "device_distinct_emails_8w": 1,
                    "device_fraud_count": 0,
                    "month": month,
                }
            )

    df = pd.DataFrame(rows)
    report = validate_batch_dataframe(df, strict=True, require_label=True)
    assert report.ok

    train_df, val_df, dev_df, test_df, windows = temporal_split(df)
    assert not train_df.empty
    assert not val_df.empty
    assert not dev_df.empty
    assert not test_df.empty
    assert windows["test"] == [7]

