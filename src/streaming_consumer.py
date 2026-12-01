from pathlib import Path

import argparse
import json
import os
import time

from datetime import datetime, timezone

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from spark_utils import (
    create_spark,
    FEATURES
)

from streaming_schema import EVENT_SCHEMA


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/best_model"

OUTPUT_PATH = ROOT / "output/predictions"

CHECKPOINT_PATH = ROOT / "checkpoints/streaming"

METRICS_PATH = ROOT / "output/metrics/streaming_batches.jsonl"

BOOTSTRAP_SERVERS = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS",
    "127.0.0.1:19092"
)

TOPIC = os.getenv(
    "KAFKA_TOPIC",
    "smartroom-sensor-events"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# COMMAND LINE ARGUMENTS
# ==========================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="SmartRoom Streaming Consumer"
    )

    parser.add_argument(
        "--trigger",
        type=int,
        default=5
    )

    parser.add_argument(
        "--max-offsets",
        type=int,
        default=500
    )

    args = parser.parse_args()

    if args.trigger <= 0:
        parser.error("Trigger must be positive")

    if args.max_offsets <= 0:
        parser.error("Max offsets must be positive")

    return args


# ==========================================
# SAVE BATCH METRICS
# ==========================================

def save_batch_metrics(metrics):

    with METRICS_PATH.open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(metrics) + "\n"
        )


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    args = parse_arguments()

    spark = create_spark(
        "SmartRoom-Streaming-Consumer"
    )

    query = None

    print("=" * 60)
    print("SMARTROOM ANALYTICS - STREAMING CONSUMER")
    print("=" * 60)

    print(f"Spark version: {spark.version}")
    print(f"Kafka broker: {BOOTSTRAP_SERVERS}")
    print(f"Kafka topic: {TOPIC}")
    print(f"Trigger: {args.trigger} seconds")
    print(f"Max offsets: {args.max_offsets}")
    print(f"Spark UI: {spark.sparkContext.uiWebUrl}")

    try:

        # ==================================
        # LOAD TRAINED MODEL
        # ==================================

        model = PipelineModel.load(
            str(MODEL_PATH)
        )

        print("\n[OK] Trained pipeline loaded")

        for stage in model.stages:

            print(
                f" - {type(stage).__name__}"
            )

        # ==================================
        # READ KAFKA STREAM
        # ==================================

        kafka_stream = (
            spark.readStream
            .format("kafka")
            .option(
                "kafka.bootstrap.servers",
                BOOTSTRAP_SERVERS
            )
            .option("subscribe", TOPIC)
            .option("startingOffsets", "earliest")
            .option(
                "maxOffsetsPerTrigger",
                args.max_offsets
            )
            .option("failOnDataLoss", "true")
            .load()
        )

        print("[OK] Kafka stream created")

        # ==================================
        # PARSE JSON
        # ==================================

        parsed = kafka_stream.select(

            F.from_json(
                F.col("value").cast("string"),
                EVENT_SCHEMA
            ).alias("event"),

            F.col("topic").alias("kafka_topic"),

            F.col("partition").alias(
                "kafka_partition"
            ),

            F.col("offset").alias(
                "kafka_offset"
            ),

            F.col("timestamp").alias(
                "kafka_timestamp"
            )

        ).select(

            "event.*",
            "kafka_topic",
            "kafka_partition",
            "kafka_offset",
            "kafka_timestamp"

        )

        parsed = (
            parsed

            .withColumn(
                "event_time",
                F.to_timestamp("date")
            )

            .withColumn(
                "sent_at",
                F.to_timestamp("sent_at")
            )
        )

        # ==================================
        # DATA VALIDATION
        # ==================================

        valid_condition = (

            F.col("event_id").isNotNull()

            & F.col("run_id").isNotNull()

            & F.col("room_id").isNotNull()

            & F.col("sequence").isNotNull()

            & (F.col("sequence") > 0)

            & F.col("event_time").isNotNull()

            & F.col("sent_at").isNotNull()

            & F.col("Occupancy").isin(0, 1)

        )

        # Missing values can be handled
        # by the trained ImputerModel.
        # Infinite values are rejected.

        for feature in FEATURES:

            sensor = F.col(feature)

            valid_condition = (

                valid_condition

                & (
                    sensor.isNull()

                    | (
                        (sensor != float("inf"))
                        & (sensor != float("-inf"))
                    )
                )
            )

        valid_condition = F.coalesce(
            valid_condition,
            F.lit(False)
        )

        # ==================================
        # MICRO-BATCH PROCESSING
        # ==================================

        def process_batch(batch_df, batch_id):

            start = time.perf_counter()

            batch_df = batch_df.cache()

            results = None

            try:

                input_count = batch_df.count()

                if input_count == 0:

                    return

                valid = batch_df.filter(
                    valid_condition
                )

                valid_count = valid.count()

                invalid_count = (
                    input_count - valid_count
                )

                print("\n" + "=" * 60)
                print(f"MICRO-BATCH: {batch_id}")
                print("=" * 60)

                print(f"Input records: {input_count}")
                print(f"Valid records: {valid_count}")
                print(f"Invalid records: {invalid_count}")

                if valid_count == 0:

                    save_batch_metrics({

                        "batch_id": batch_id,
                        "input_records": input_count,
                        "valid_records": 0,
                        "invalid_records": invalid_count,
                        "predictions": 0,
                        "processing_seconds": round(
                            time.perf_counter() - start,
                            4
                        )
                    })

                    return

                # ==============================
                # MACHINE LEARNING INFERENCE
                # ==============================

                predictions = model.transform(
                    valid
                )

                results = (
                    predictions

                    .withColumn(
                        "occupied_probability",
                        vector_to_array(
                            F.col("probability")
                        )[1]
                    )

                    .withColumn(
                        "prediction",
                        F.col("prediction").cast("int")
                    )

                    .withColumn(
                        "room_status",

                        F.when(
                            F.col("prediction") == 1,
                            F.lit("Occupied")
                        ).otherwise(
                            F.lit("Empty")
                        )
                    )

                    .withColumn(
                        "correct",
                        F.col("prediction")
                        == F.col("Occupancy")
                    )

                    .withColumn(
                        "processed_at",
                        F.current_timestamp()
                    )

                    .withColumn(
                        "latency_ms",
                        (
                            F.col("processed_at").cast("double")
                            - F.col("sent_at").cast("double")
                        ) * 1000
                    )

                    .withColumn(
                        "batch_id",
                        F.lit(batch_id).cast("long")
                    )

                    .select(
                        "event_id",
                        "run_id",
                        "sequence",
                        "room_id",
                        "event_time",
                        "sent_at",
                        "processed_at",
                        *FEATURES,
                        "Occupancy",
                        "prediction",
                        "occupied_probability",
                        "room_status",
                        "correct",
                        "latency_ms",
                        "batch_id",
                        "kafka_topic",
                        "kafka_partition",
                        "kafka_offset",
                        "kafka_timestamp"
                    )

                    .cache()
                )

                # ==============================
                # BATCH STATISTICS
                # ==============================

                stats = results.agg(

                    F.count("*").alias(
                        "records"
                    ),

                    F.sum("prediction").alias(
                        "occupied"
                    ),

                    F.sum(
                        F.col("correct").cast("int")
                    ).alias("correct_count"),

                    F.avg("latency_ms").alias(
                        "avg_latency_ms"
                    ),

                    F.max("latency_ms").alias(
                        "max_latency_ms"
                    )

                ).first()

                count = stats["records"]

                occupied = int(stats["occupied"])

                correct = int(
                    stats["correct_count"]
                )

                accuracy = correct / count

                print(f"Predictions: {count}")
                print(f"Predicted occupied: {occupied}")
                print(f"Predicted empty: {count - occupied}")
                print(f"Batch accuracy: {accuracy:.2%}")

                print(
                    "Average event latency: "
                    f"{stats['avg_latency_ms']:.2f} ms"
                )

                print("\nSample predictions:")

                results.orderBy(
                    "kafka_partition",
                    "kafka_offset"
                ).select(
                    "sequence",
                    "Light",
                    "CO2",
                    "Occupancy",
                    "prediction",
                    "occupied_probability"
                ).show(5, truncate=False)

                # ==============================
                # SAVE PARQUET RESULTS
                # ==============================

                batch_path = (
                    OUTPUT_PATH
                    / f"batch_id={batch_id:08d}"
                )

                (
                    results.drop("batch_id")
                    .write
                    .mode("overwrite")
                    .parquet(str(batch_path))
                )

                elapsed = time.perf_counter() - start

                # ==============================
                # SAVE PERFORMANCE METRICS
                # ==============================

                metrics = {

                    "batch_id": batch_id,

                    "recorded_at": datetime.now(
                        timezone.utc
                    ).isoformat(),

                    "input_records": input_count,

                    "valid_records": valid_count,

                    "invalid_records": invalid_count,

                    "predictions": count,

                    "predicted_occupied": occupied,

                    "predicted_empty": count - occupied,

                    "correct_predictions": correct,

                    "incorrect_predictions": count - correct,

                    "accuracy": accuracy,

                    "avg_latency_ms": float(
                        stats["avg_latency_ms"]
                    ),

                    "max_latency_ms": float(
                        stats["max_latency_ms"]
                    ),

                    "processing_seconds": round(
                        elapsed,
                        4
                    ),

                    "processing_throughput": round(
                        count / elapsed,
                        4
                    )

                }

                save_batch_metrics(metrics)

                print(f"[OK] Results saved: {batch_path}")

                print(
                    f"Processing time: {elapsed:.3f} s"
                )

                print(
                    f"SUCCESS: Batch {batch_id} completed."
                )

            finally:

                if results is not None:

                    results.unpersist()

                batch_df.unpersist()

        # ==================================
        # START STREAMING QUERY
        # ==================================

        query = (
            parsed.writeStream
            .queryName("smartroom_predictions")
            .outputMode("append")

            .option(
                "checkpointLocation",
                str(CHECKPOINT_PATH)
            )

            .trigger(
                processingTime=f"{args.trigger} seconds"
            )

            .foreachBatch(process_batch)

            .start()
        )

        print("\n[OK] Streaming query started")
        print(f"Query ID: {query.id}")
        print("Waiting for Kafka sensor events...")
        print("Press Ctrl+C to stop.\n")

        # ==================================
        # MONITOR STREAMING PROGRESS
        # ==================================

        last_batch_id = None

        while query.isActive:

            progress = query.lastProgress

            if progress:

                batch_id = progress.get("batchId")

                if batch_id != last_batch_id:

                    last_batch_id = batch_id

                    if progress.get("numInputRows", 0) > 0:

                        print("\nSTREAMING PROGRESS:")

                        print(json.dumps({

                            "batch_id": batch_id,

                            "input_rows":
                                progress.get("numInputRows"),

                            "input_rows_per_second":
                                progress.get("inputRowsPerSecond"),

                            "processed_rows_per_second":
                                progress.get("processedRowsPerSecond"),

                            "duration_ms":
                                progress.get("durationMs")

                        }, indent=2))

            time.sleep(1)

        query.awaitTermination()

    except KeyboardInterrupt:

        print("\nStreaming stopped by user.")

    finally:

        if query is not None and query.isActive:

            query.stop()

        spark.stop()

        print("Spark Streaming Consumer stopped.")


if __name__ == "__main__":

    main()
