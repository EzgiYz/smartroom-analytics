#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

cd "$PROJECT_ROOT"

mkdir -p runtime/kafka-data
mkdir -p runtime/kafka-logs

echo "========================================"
echo " SMARTROOM - KAFKA INITIALIZATION"
echo "========================================"

if [ -f runtime/kafka-data/meta.properties ]; then

    echo "Kafka storage already initialized."
    echo "Skipping format operation."

    exit 0

fi

CLUSTER_ID="$("$KAFKA_HOME/bin/kafka-storage.sh" random-uuid)"

echo "Cluster ID: $CLUSTER_ID"

"$KAFKA_HOME/bin/kafka-storage.sh" format \
    -t "$CLUSTER_ID" \
    -c "$PROJECT_ROOT/config/kafka.properties"

echo "SUCCESS: Kafka storage initialized."
