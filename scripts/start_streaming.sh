#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

cd "$PROJECT_ROOT"

source .venv/bin/activate

mkdir -p runtime/ivy
mkdir -p output/predictions
mkdir -p checkpoints
mkdir -p output/metrics

exec "$VIRTUAL_ENV/bin/spark-submit" \
    --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.7 \
    --conf "spark.jars.ivy=$PROJECT_ROOT/runtime/ivy" \
    --conf "spark.jars.ivySettings=$PROJECT_ROOT/config/ivysettings.xml" \
    "$PROJECT_ROOT/src/streaming_consumer.py" \
    "$@"
