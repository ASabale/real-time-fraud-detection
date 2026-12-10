FROM tabulario/spark-iceberg:latest

USER root

COPY pipelines/requirements.txt /tmp/pipelines-requirements.txt

# Pre-install runtime dependencies for training/inference so containers are immutable.
RUN pip install --no-cache-dir -r /tmp/pipelines-requirements.txt \
    && pip install --no-cache-dir pandas numpy \
    && rm -f /tmp/pipelines-requirements.txt

