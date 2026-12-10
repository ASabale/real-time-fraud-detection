"""
Real-Time Inference Pipeline (Pipeline 1)
============================================
Spark Structured Streaming consumer that:
  1. Reads events from Kafka topic 'traffic-data'
  2. Parses JSON into a structured DataFrame
  3. Loads the champion ensemble model from MLflow
  4. Scores each event with the ensemble (supervised + autoencoder)
  5. Writes enriched predictions to Iceberg table 'db.fraud_predictions'
  6. Writes raw events to Iceberg table 'db.fraud_events'

This implementation includes:
  - Shared data contract validation for streaming micro-batches
  - Vectorized partition scoring via mapInPandas (no driver toPandas bottleneck)
  - Basic Prometheus metrics for operational observability
"""

import datetime
import logging
import os
import time
import uuid
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, current_timestamp, from_json
from pyspark.sql.types import BooleanType, DoubleType, IntegerType, StringType, StructType, TimestampType

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "batch"))
from common.data_contracts import validate_stream_spark_dataframe
from common.structured_logging import log_event

try:
    from prometheus_client import Counter, Gauge, Histogram, start_http_server
except Exception:  # pragma: no cover
    class _MetricNoop:
        def labels(self, *args, **kwargs):
            return self

        def inc(self, *args, **kwargs):
            return None

        def set(self, *args, **kwargs):
            return None

        def observe(self, *args, **kwargs):
            return None

    Counter = Gauge = Histogram = lambda *args, **kwargs: _MetricNoop()

    def start_http_server(*args, **kwargs):
        return None


logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_INTERNAL", "kafka:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "traffic-data")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("ENSEMBLE_MODEL_NAME", "fraud-ensemble")
PREDICTIONS_TABLE = os.getenv("ICEBERG_PREDICTIONS_TABLE", "db.fraud_predictions")
RAW_TABLE = os.getenv("ICEBERG_RAW_TABLE", "db.fraud_events")
CHECKPOINT_BASE = os.getenv("CHECKPOINT_PATH", "/home/iceberg/warehouse/checkpoints")
STRICT_STREAM_CONTRACT = os.getenv("STRICT_STREAM_CONTRACT", "false").lower() == "true"
METRICS_PORT = int(os.getenv("INFERENCE_METRICS_PORT", "9108"))
RUN_CONTEXT_ID = os.getenv("RUN_CONTEXT_ID", str(uuid.uuid4()))
FALLBACK_OUTPUT_PATH = os.getenv("INFERENCE_FALLBACK_PATH", "/home/iceberg/warehouse/fallback")

# ---------------------------------------------------------------------------
# Kafka message schema (all 32 columns from the fraud dataset)
# ---------------------------------------------------------------------------
FRAUD_SCHEMA = (
    StructType()
    .add("fraud_bool", IntegerType())
    .add("income", DoubleType())
    .add("name_email_similarity", DoubleType())
    .add("prev_address_months_count", IntegerType())
    .add("current_address_months_count", IntegerType())
    .add("customer_age", IntegerType())
    .add("days_since_request", DoubleType())
    .add("intended_balcon_amount", DoubleType())
    .add("payment_type", StringType())
    .add("zip_count_4w", IntegerType())
    .add("velocity_6h", DoubleType())
    .add("velocity_24h", DoubleType())
    .add("velocity_4w", DoubleType())
    .add("bank_branch_count_8w", IntegerType())
    .add("date_of_birth_distinct_emails_4w", IntegerType())
    .add("employment_status", StringType())
    .add("credit_risk_score", IntegerType())
    .add("email_is_free", IntegerType())
    .add("housing_status", StringType())
    .add("phone_home_valid", IntegerType())
    .add("phone_mobile_valid", IntegerType())
    .add("bank_months_count", IntegerType())
    .add("has_other_cards", IntegerType())
    .add("proposed_credit_limit", DoubleType())
    .add("foreign_request", IntegerType())
    .add("source", StringType())
    .add("session_length_in_minutes", DoubleType())
    .add("device_os", StringType())
    .add("keep_alive_session", IntegerType())
    .add("device_distinct_emails_8w", IntegerType())
    .add("device_fraud_count", IntegerType())
    .add("month", IntegerType())
)

# All 32 raw columns
RAW_COLUMNS = [field.name for field in FRAUD_SCHEMA.fields]

# Prediction output schema (raw + model outputs)
PREDICTION_SCHEMA = (
    StructType()
    .add("fraud_bool", IntegerType())
    .add("income", DoubleType())
    .add("name_email_similarity", DoubleType())
    .add("prev_address_months_count", IntegerType())
    .add("current_address_months_count", IntegerType())
    .add("customer_age", IntegerType())
    .add("days_since_request", DoubleType())
    .add("intended_balcon_amount", DoubleType())
    .add("payment_type", StringType())
    .add("zip_count_4w", IntegerType())
    .add("velocity_6h", DoubleType())
    .add("velocity_24h", DoubleType())
    .add("velocity_4w", DoubleType())
    .add("bank_branch_count_8w", IntegerType())
    .add("date_of_birth_distinct_emails_4w", IntegerType())
    .add("employment_status", StringType())
    .add("credit_risk_score", IntegerType())
    .add("email_is_free", IntegerType())
    .add("housing_status", StringType())
    .add("phone_home_valid", IntegerType())
    .add("phone_mobile_valid", IntegerType())
    .add("bank_months_count", IntegerType())
    .add("has_other_cards", IntegerType())
    .add("proposed_credit_limit", DoubleType())
    .add("foreign_request", IntegerType())
    .add("source", StringType())
    .add("session_length_in_minutes", DoubleType())
    .add("device_os", StringType())
    .add("keep_alive_session", IntegerType())
    .add("device_distinct_emails_8w", IntegerType())
    .add("device_fraud_count", IntegerType())
    .add("month", IntegerType())
    .add("fraud_score", DoubleType())
    .add("supervised_score", DoubleType())
    .add("autoencoder_score", DoubleType())
    .add("predicted_label", IntegerType())
    .add("model_version", StringType())
    .add("model_name", StringType())
    .add("scored_at", TimestampType())
)

# Observability metrics
STREAM_ROWS_PROCESSED = Counter(
    "fraud_stream_rows_processed_total",
    "Total rows observed in streaming micro-batches",
)
STREAM_ROWS_SCORED = Counter(
    "fraud_stream_rows_scored_total",
    "Total rows successfully scored and written",
)
STREAM_SCORING_ERRORS = Counter(
    "fraud_stream_scoring_errors_total",
    "Total scoring errors while processing micro-batches",
)
STREAM_CONTRACT_VIOLATIONS = Counter(
    "fraud_stream_contract_violations_total",
    "Total micro-batches with data contract violations",
)
STREAM_BATCH_DURATION = Histogram(
    "fraud_stream_batch_duration_seconds",
    "Micro-batch scoring duration in seconds",
)
STREAM_LAST_BATCH_ROWS = Gauge(
    "fraud_stream_last_batch_rows",
    "Row count in the latest scored micro-batch",
)
STREAM_LAST_BATCH_SCORE_MEAN = Gauge(
    "fraud_stream_last_batch_score_mean",
    "Mean fraud score in the latest scored micro-batch",
)
STREAM_MODEL_INFO = Gauge(
    "fraud_stream_model_info",
    "Model version info as labeled gauge",
    ["model_name", "model_version"],
)


def create_iceberg_tables(spark: SparkSession):
    """Create Iceberg tables if they don't exist."""
    logger.info("Creating Iceberg tables if they don't exist...")

    # --- Raw events table ---
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {RAW_TABLE} (
            fraud_bool INT,
            income DOUBLE,
            name_email_similarity DOUBLE,
            prev_address_months_count INT,
            current_address_months_count INT,
            customer_age INT,
            days_since_request DOUBLE,
            intended_balcon_amount DOUBLE,
            payment_type STRING,
            zip_count_4w INT,
            velocity_6h DOUBLE,
            velocity_24h DOUBLE,
            velocity_4w DOUBLE,
            bank_branch_count_8w INT,
            date_of_birth_distinct_emails_4w INT,
            employment_status STRING,
            credit_risk_score INT,
            email_is_free INT,
            housing_status STRING,
            phone_home_valid INT,
            phone_mobile_valid INT,
            bank_months_count INT,
            has_other_cards INT,
            proposed_credit_limit DOUBLE,
            foreign_request INT,
            source STRING,
            session_length_in_minutes DOUBLE,
            device_os STRING,
            keep_alive_session INT,
            device_distinct_emails_8w INT,
            device_fraud_count INT,
            month INT,
            has_label BOOLEAN,
            ingested_at TIMESTAMP
        ) USING iceberg
    """)

    # --- Predictions table ---
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {PREDICTIONS_TABLE} (
            fraud_bool INT,
            income DOUBLE,
            name_email_similarity DOUBLE,
            prev_address_months_count INT,
            current_address_months_count INT,
            customer_age INT,
            days_since_request DOUBLE,
            intended_balcon_amount DOUBLE,
            payment_type STRING,
            zip_count_4w INT,
            velocity_6h DOUBLE,
            velocity_24h DOUBLE,
            velocity_4w DOUBLE,
            bank_branch_count_8w INT,
            date_of_birth_distinct_emails_4w INT,
            employment_status STRING,
            credit_risk_score INT,
            email_is_free INT,
            housing_status STRING,
            phone_home_valid INT,
            phone_mobile_valid INT,
            bank_months_count INT,
            has_other_cards INT,
            proposed_credit_limit DOUBLE,
            foreign_request INT,
            source STRING,
            session_length_in_minutes DOUBLE,
            device_os STRING,
            keep_alive_session INT,
            device_distinct_emails_8w INT,
            device_fraud_count INT,
            month INT,
            fraud_score DOUBLE,
            supervised_score DOUBLE,
            autoencoder_score DOUBLE,
            predicted_label INT,
            model_version STRING,
            model_name STRING,
            scored_at TIMESTAMP
        ) USING iceberg
    """)

    # --- Model metrics table ---
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS db.model_metrics (
            run_id STRING,
            model_version STRING,
            trained_at TIMESTAMP,
            training_rows BIGINT,
            accuracy DOUBLE,
            precision_score DOUBLE,
            recall DOUBLE,
            f1_score DOUBLE,
            auc_roc DOUBLE,
            supervised_auc DOUBLE,
            autoencoder_auc DOUBLE,
            ensemble_auc DOUBLE,
            is_champion BOOLEAN
        ) USING iceberg
    """)

    logger.info("Iceberg tables created/verified successfully.")


def load_ensemble_model():
    """Load the champion ensemble model from MLflow."""
    import mlflow.pyfunc

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    try:
        model_uri = f"models:/{MODEL_NAME}/Production"
        logger.info("Loading model from %s ...", model_uri)
        model = mlflow.pyfunc.load_model(model_uri)
        logger.info("Model loaded successfully.")
        return model
    except Exception as e:
        logger.warning("Could not load model from MLflow: %s", e)
        logger.warning("Running in passthrough mode (no predictions will be generated).")
        return None


def run_inference_pipeline():
    """Main entry point for the real-time inference pipeline."""
    logger.info("=" * 70)
    logger.info("FRAUD DETECTION - REAL-TIME INFERENCE PIPELINE")
    logger.info("run_context_id=%s", RUN_CONTEXT_ID)
    logger.info("=" * 70)
    log_event(logger, "inference_pipeline_start", run_context_id=RUN_CONTEXT_ID, model_name=MODEL_NAME)
    start_http_server(METRICS_PORT)
    logger.info("Prometheus metrics exposed on port %d", METRICS_PORT)

    # --- Create Spark Session ---
    spark = (
        SparkSession.builder
        .appName("fraud_realtime_inference")
        .config("spark.sql.catalog.demo", "org.apache.iceberg.spark.SparkCatalog")
        .config("spark.sql.catalog.demo.type", "rest")
        .config("spark.sql.catalog.demo.uri", "http://rest:8181")
        .config("spark.sql.catalog.demo.io-impl", "org.apache.iceberg.aws.s3.S3FileIO")
        .config("spark.sql.catalog.demo.warehouse", "s3://warehouse")
        .config("spark.sql.catalog.demo.s3.endpoint", "http://minio:9000")
        .config("spark.sql.catalog.demo.s3.path-style-access", "true")
        .config(
            "spark.executorEnv.PYTHONPATH",
            "/home/iceberg/pipelines:/home/iceberg/pipelines/batch",
        )
        .getOrCreate()
    )

    logger.info("Spark session created.")

    # --- Create Iceberg tables ---
    iceberg_ready = True
    try:
        create_iceberg_tables(spark)
    except Exception as e:
        iceberg_ready = False
        logger.error("Iceberg init failed, enabling fallback output mode: %s", e)
        log_event(
            logger,
            "iceberg_init_failed",
            run_context_id=RUN_CONTEXT_ID,
            error=str(e),
        )

    # --- Load model ---
    model = load_ensemble_model()

    # --- Read from Kafka ---
    logger.info("Connecting to Kafka at %s, topic: %s", KAFKA_BOOTSTRAP, KAFKA_TOPIC)

    df_raw = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
        .option("subscribe", KAFKA_TOPIC)
        .option("startingOffsets", "earliest")
        .load()
    )

    # --- Parse JSON ---
    df_parsed = (
        df_raw
        .selectExpr("CAST(value AS STRING) as json_string")
        .select(from_json(col("json_string"), FRAUD_SCHEMA).alias("data"))
        .select("data.*")
    )

    # --- Write raw events to Iceberg ---
    if iceberg_ready:
        raw_query = (
            df_parsed
            .withColumn("has_label", col("fraud_bool").isNotNull())
            .withColumn("ingested_at", current_timestamp())
            .writeStream
            .format("iceberg")
            .outputMode("append")
            .option("checkpointLocation", f"{CHECKPOINT_BASE}/fraud_events")
            .toTable(RAW_TABLE)
        )
        logger.info("Raw events stream started -> %s", RAW_TABLE)
    else:
        def write_raw_fallback(batch_df: DataFrame, batch_id: int):
            if batch_df.isEmpty():
                return
            out = (
                batch_df
                .withColumn("has_label", col("fraud_bool").isNotNull())
                .withColumn("ingested_at", current_timestamp())
            )
            out.write.mode("append").parquet(f"{FALLBACK_OUTPUT_PATH}/fraud_events")

        raw_query = (
            df_parsed
            .writeStream
            .foreachBatch(write_raw_fallback)
            .option("checkpointLocation", f"{CHECKPOINT_BASE}/fraud_events_fallback")
            .start()
        )
        logger.warning("Raw events stream started in fallback mode -> %s/fraud_events", FALLBACK_OUTPUT_PATH)

    # --- Write predictions to Iceberg ---
    if model is not None:
        STREAM_MODEL_INFO.labels(model_name=MODEL_NAME, model_version="Production").set(1)

        # Use foreachBatch + mapInPandas for partitioned vectorized scoring.
        def score_batch(batch_df: DataFrame, batch_id: int):
            """Score a micro-batch with the ensemble model."""
            if batch_df.isEmpty():
                return

            batch_start = time.time()
            batch_count = batch_df.count()
            STREAM_ROWS_PROCESSED.inc(batch_count)
            logger.info("Scoring batch %d (%d rows)...", batch_id, batch_count)
            log_event(
                logger,
                "stream_batch_received",
                run_context_id=RUN_CONTEXT_ID,
                batch_id=batch_id,
                rows=batch_count,
            )

            report = validate_stream_spark_dataframe(
                batch_df,
                strict=False,
                require_label=False,
            )
            if report.errors:
                STREAM_CONTRACT_VIOLATIONS.inc()
                logger.error("Batch %d contract violations: %s", batch_id, report.errors)
                log_event(
                    logger,
                    "stream_contract_violation",
                    run_context_id=RUN_CONTEXT_ID,
                    batch_id=batch_id,
                    errors=report.errors,
                )
                if STRICT_STREAM_CONTRACT:
                    raise ValueError(f"Contract violations in batch {batch_id}: {report.errors}")

            try:
                def score_partition(iterator):
                    for pdf in iterator:
                        if pdf.empty:
                            continue
                        predictions = model.predict(pdf)
                        output = pdf.copy()
                        output["fraud_score"] = predictions["fraud_score"].values
                        output["supervised_score"] = predictions["supervised_score"].values
                        output["autoencoder_score"] = predictions["autoencoder_score"].values
                        output["predicted_label"] = predictions["predicted_label"].values.astype(int)
                        output["model_version"] = "Production"
                        output["model_name"] = MODEL_NAME
                        output["scored_at"] = datetime.datetime.utcnow()
                        yield output

                pred_df = batch_df.mapInPandas(score_partition, schema=PREDICTION_SCHEMA)
                scored_count = pred_df.count()
                if iceberg_ready:
                    pred_df.writeTo(PREDICTIONS_TABLE).append()
                else:
                    pred_df.write.mode("append").parquet(f"{FALLBACK_OUTPUT_PATH}/fraud_predictions")

                STREAM_ROWS_SCORED.inc(scored_count)
                STREAM_LAST_BATCH_ROWS.set(scored_count)
                score_mean_row = pred_df.agg({"fraud_score": "avg"}).collect()[0]
                score_mean = float(score_mean_row["avg(fraud_score)"] or 0.0)
                STREAM_LAST_BATCH_SCORE_MEAN.set(score_mean)
                logger.info(
                    "Batch %d scored: %d predictions written, score_mean=%.6f",
                    batch_id,
                    scored_count,
                    score_mean,
                )
                log_event(
                    logger,
                    "stream_batch_scored",
                    run_context_id=RUN_CONTEXT_ID,
                    batch_id=batch_id,
                    scored_rows=scored_count,
                    score_mean=score_mean,
                )
            except Exception as e:
                STREAM_SCORING_ERRORS.inc()
                logger.error("Error scoring batch %d: %s", batch_id, e)
                log_event(
                    logger,
                    "stream_batch_error",
                    run_context_id=RUN_CONTEXT_ID,
                    batch_id=batch_id,
                    error=str(e),
                )
                raise
            finally:
                elapsed = time.time() - batch_start
                STREAM_BATCH_DURATION.observe(elapsed)

        predictions_query = (
            df_parsed
            .writeStream
            .foreachBatch(score_batch)
            .option("checkpointLocation", f"{CHECKPOINT_BASE}/fraud_predictions")
            .start()
        )
        if iceberg_ready:
            logger.info("Predictions stream started -> %s", PREDICTIONS_TABLE)
        else:
            logger.warning(
                "Predictions stream started in fallback mode -> %s/fraud_predictions",
                FALLBACK_OUTPUT_PATH,
            )
    else:
        logger.warning("No model loaded. Only raw events will be stored.")
        predictions_query = None

    # --- Await termination ---
    logger.info("Streams running. Waiting for termination...")
    raw_query.awaitTermination()
    if predictions_query is not None:
        predictions_query.awaitTermination()


if __name__ == "__main__":
    run_inference_pipeline()
