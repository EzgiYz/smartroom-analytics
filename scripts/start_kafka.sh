#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

cd "$PROJECT_ROOT"

mkdir -p "$LOG_DIR"

echo "========================================"
echo " SMARTROOM - STARTING KAFKA"
echo "========================================"

if [ ! -f runtime/kafka-data/meta.properties ]; then

    echo "ERROR: Kafka storage is not initialized."
    echo "Run ./scripts/init_kafka.sh first."

    exit 1

fi

if ss -ltnH | grep -E ':(19092|19093)[[:space:]]' > /dev/null; then

    echo "ERROR: Kafka broker or controller port is already in use."

    exit 1

fi

echo "Broker: $KAFKA_BOOTSTRAP_SERVERS"

exec "$KAFKA_HOME/bin/kafka-server-start.sh" \
    "$PROJECT_ROOT/config/kafka.properties"
