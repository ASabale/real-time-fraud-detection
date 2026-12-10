# ML Pipeline

This document describes the current CPU-based training and model lifecycle strategy.

## Pipeline Overview

```mermaid
flowchart LR
  source[db_fraud_events_has_label_true] --> contract[DataContractChecks]
  contract --> temporal[TemporalSplitByMonth]
  temporal --> fe[FeatureEngineering]
  fe --> xgb[XGBoostTraining]
  fe --> ae[AutoencoderTraining]
  xgb --> stack[StackingMetaLearner]
  ae --> stack
  stack --> calibrate[ThresholdCalibration]
  calibrate --> eval[DevTestAndTestEvaluation]
  eval --> fairness[FairnessSliceReport]
  eval --> registry[MLflowChampionChallenger]
```

## Temporal Validation Strategy

The pipeline now prioritizes **month-based windows** to reduce leakage.

```mermaid
flowchart LR
  m0[Month0] --> train[TrainWindow]
  m1[Month1] --> train
  m2[Month2] --> train
  m3[Month3] --> train
  m4[Month4] --> train
  m5[Month5] --> val[ValidationWindow]
  m6[Month6] --> dev[DevTestWindow]
  m7[Month7] --> test[TestWindow]
```

Configurable via `.env`:

- `TRAIN_MONTHS`
- `VAL_MONTHS`
- `DEV_TEST_MONTHS`
- `TEST_MONTHS`

If `month` is unavailable, the pipeline falls back to stratified random split.

## Key Modeling Notes

- Sentinel values are normalized before feature transforms.
- SMOTE is applied only on train folds.
- Autoencoder is trained on non-fraud rows.
- Ensemble threshold is calibrated from validation output using `TARGET_PRECISION`.
- Fairness slices are logged as artifacts and metrics.

## MLflow Lifecycle

```mermaid
stateDiagram-v2
  [*] --> NoneStage
  NoneStage --> Production: PromoteIfImproved
  Production --> Archived: Superseded
  NoneStage --> Archived: RejectedOrDeprecated
```

Logged artifacts and metadata:

- feature engineering pipeline
- fairness report CSV
- run parameters (including temporal windows and threshold target)
- model metrics for supervised, autoencoder, ensemble, dev-test, and test

## Retraining Loop

Retraining is triggered from new labeled events and updates the production stage through champion/challenger comparison.

## Roadmap Notes

- Add statistical drift monitors on feature and score distributions.
- Add delayed-label monitoring to close the online/offline metric gap.
- Add optional shadow evaluation for challenger models in streaming runtime.
