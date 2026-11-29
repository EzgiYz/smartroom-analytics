#!/usr/bin/env bash

export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export KAFKA_HOME="${KAFKA_HOME:-$HOME/big-data-project3/kafka}"

export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-17-openjdk-amd64}"

export KAFKA_BOOTSTRAP_SERVERS="127.0.0.1:19092"

export KAFKA_TOPIC="smartroom-sensor-events"

export KAFKA_TEST_TOPIC="smartroom-test-events"

export KAFKA_HEAP_OPTS="-Xms256m -Xmx512m"

export LOG_DIR="$PROJECT_ROOT/runtime/kafka-logs"

export PYSPARK_PYTHON="$PROJECT_ROOT/.venv/bin/python"

export SPARK_LOCAL_IP="127.0.0.1"

export PATH="$JAVA_HOME/bin:$KAFKA_HOME/bin:$PATH"
