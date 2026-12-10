# Data Dictionary

## Dataset Summary

- Source: BAF synthetic account opening fraud dataset
- Approximate size: 1,000,000 rows
- Feature count: 32 raw fields
- Target: `fraud_bool` (binary)
- Imbalance: roughly 1.1% fraud

## Table Relationships

```mermaid
erDiagram
  fraud_events ||--o{ fraud_predictions : scored_from
  model_registry ||--o{ fraud_predictions : model_used_by
  model_registry ||--o{ model_metrics : evaluated_in
```

## Raw Events Table

`db.fraud_events` stores incoming events and ingestion metadata.

### Core Columns by Domain

| Domain | Columns |
|---|---|
| Identity and profile | `income`, `customer_age`, `name_email_similarity`, `employment_status`, `housing_status` |
| Address and account history | `prev_address_months_count`, `current_address_months_count`, `bank_months_count`, `days_since_request` |
| Transaction characteristics | `intended_balcon_amount`, `payment_type`, `proposed_credit_limit`, `foreign_request`, `source` |
| Velocity and graph-like features | `zip_count_4w`, `velocity_6h`, `velocity_24h`, `velocity_4w`, `bank_branch_count_8w`, `date_of_birth_distinct_emails_4w` |
| Device and session | `device_os`, `session_length_in_minutes`, `keep_alive_session`, `device_distinct_emails_8w`, `device_fraud_count` |
| Validation/support | `email_is_free`, `phone_home_valid`, `phone_mobile_valid`, `has_other_cards`, `credit_risk_score`, `month` |
| Label | `fraud_bool` |

### Sentinel Missing Rules

These are converted to missing values in feature preprocessing.

## Predictions Table

`db.fraud_predictions` includes original fields plus model outputs.

| Column | Meaning |
|---|---|
| `fraud_score` | Final ensemble probability |
| `supervised_score` | XGBoost fraud probability |
| `autoencoder_score` | Normalized anomaly score |
| `predicted_label` | Thresholded class output |
| `model_version` | Registry version used |
| `model_name` | Registry model name |
| `scored_at` | Inference timestamp |

## Model Metrics Table

`db.model_metrics` stores training and evaluation outputs.

| Metric group | Examples |
|---|---|
| Global quality | `accuracy`, `precision_score`, `recall`, `f1_score`, `auc_roc` |
| Component quality | `supervised_auc`, `autoencoder_auc`, `ensemble_auc` |
| Lifecycle | `run_id`, `model_version`, `trained_at`, `is_champion` |


## Range and Domain Notes

- Binary features are expected in `{0,1}`.
- `month` is expected in `[0,7]` and used for temporal splits.
- `source` is expected in `{INTERNET, TELEAPP}`.
- `device_os` expected values map to known lower-case operating system categories.

## Assumptions

1. Historical events include reliable labels.
2. Simulation events are unlabeled at scoring time.
3. The dataset is synthetic and suitable for experimentation and demonstration.
4. Label delay is expected in realistic post-decision fraud workflows.
