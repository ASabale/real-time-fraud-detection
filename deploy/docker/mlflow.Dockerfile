FROM ghcr.io/mlflow/mlflow:v2.19.0

USER root

RUN pip install --no-cache-dir psycopg2-binary boto3

