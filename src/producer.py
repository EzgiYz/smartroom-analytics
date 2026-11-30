from pathlib import Path
from datetime import datetime, timezone

import argparse
import csv
import json
import math
import os
import time
import uuid

from kafka import KafkaProducer


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/processed/streaming.csv"

BOOTSTRAP_SERVERS = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS",
    "127.0.0.1:19092"
)

MAIN_TOPIC = os.getenv(
    "KAFKA_TOPIC",
    "smartroom-sensor-events"
)

TEST_TOPIC = os.getenv(
    "KAFKA_TEST_TOPIC",
    "smartroom-test-events"
)

FEATURES = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio"
]

ROOM_ID = "room-001"


# ==========================================
# COMMAND LINE ARGUMENTS
# ==========================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="SmartRoom Kafka Sensor Producer"
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Delay between messages in seconds"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum records to send. 0 means all."
    )

    parser.add_argument(
        "--topic",
        choices=[MAIN_TOPIC, TEST_TOPIC],
        default=MAIN_TOPIC,
        help="Kafka destination topic"
    )

    args = parser.parse_args()

    if not math.isfinite(args.interval) or args.interval < 0:

        parser.error("Interval must be finite and non-negative")

    if args.limit < 0:

        parser.error("Limit must be non-negative")

    return args


# ==========================================
# KAFKA CONNECTION
# ==========================================

def create_producer():

    return KafkaProducer(
        bootstrap_servers=BOOTSTRAP_SERVERS,

        client_id="smartroom-producer",

        value_serializer=lambda value: json.dumps(
            value,
            allow_nan=False
        ).encode("utf-8"),

        key_serializer=lambda key: key.encode(
            "utf-8"
        ),

        acks="all",

        retries=3,

        max_in_flight_requests_per_connection=1,

        request_timeout_ms=10000,

        max_block_ms=10000
    )


# ==========================================
# BUILD SENSOR EVENT
# ==========================================

def create_event(row, run_id, sequence):

    event = {
        "event_id": f"{run_id}-{sequence}",
        "run_id": run_id,
        "sequence": sequence,
        "room_id": ROOM_ID,

        "date": row["date"],

        "sent_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    for feature in FEATURES:

        value = float(row[feature])

        if not math.isfinite(value):

            raise ValueError(
                f"Invalid value: {feature}"
            )

        event[feature] = value

    occupancy = int(row["Occupancy"])

    if occupancy not in [0, 1]:

        raise ValueError(
            "Invalid occupancy label"
        )

    event["Occupancy"] = occupancy

    return event


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    args = parse_arguments()

    if not DATA_PATH.exists():

        raise FileNotFoundError(DATA_PATH)

    run_id = uuid.uuid4().hex

    sent_count = 0

    producer = None

    completed = False

    start = time.perf_counter()

    print("=" * 60)
    print("SMARTROOM ANALYTICS - KAFKA PRODUCER")
    print("=" * 60)

    print(f"Broker: {BOOTSTRAP_SERVERS}")
    print(f"Topic: {args.topic}")
    print(f"Dataset: {DATA_PATH}")
    print(f"Room: {ROOM_ID}")
    print(f"Run ID: {run_id}")
    print(f"Interval: {args.interval} seconds")
    print(f"Limit: {args.limit or 'ALL'}")

    try:

        producer = create_producer()

        print("[OK] Kafka producer initialized")
        print("\nStarting sensor stream...\n")

        with DATA_PATH.open(
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for sequence, row in enumerate(
                reader,
                start=1
            ):

                if args.limit and sequence > args.limit:

                    break

                if sent_count > 0:

                    time.sleep(args.interval)

                event = create_event(
                    row,
                    run_id,
                    sequence
                )

                future = producer.send(
                    args.topic,
                    key=ROOM_ID,
                    value=event
                )

                metadata = future.get(
                    timeout=60
                )

                sent_count += 1

                status = (
                    "Occupied"
                    if event["Occupancy"] == 1
                    else "Empty"
                )

                print(
                    f"[SENT {sent_count:05d}] "
                    f"partition={metadata.partition} | "
                    f"offset={metadata.offset} | "
                    f"temp={event['Temperature']:.2f} | "
                    f"light={event['Light']:.2f} | "
                    f"co2={event['CO2']:.2f} | "
                    f"actual={status}"
                )

        producer.flush()

        completed = True

    except KeyboardInterrupt:

        print("\nProducer stopped by user.")

    except Exception as error:

        print(f"\nERROR: {error}")

        raise

    finally:

        if producer is not None:

            producer.close(timeout=10)

        elapsed = time.perf_counter() - start

        print("\n" + "=" * 60)
        print("PRODUCER SUMMARY")
        print("=" * 60)

        print(f"Run ID: {run_id}")
        print(f"Topic: {args.topic}")
        print(f"Acknowledged messages: {sent_count}")
        print(f"Duration: {elapsed:.2f} seconds")

        if elapsed > 0:

            print(
                "Average throughput: "
                f"{sent_count / elapsed:.2f} events/sec"
            )

        if completed:

            print("SUCCESS: Sensor streaming completed.")

        else:

            print("Streaming ended before completion.")

        print("=" * 60)


if __name__ == "__main__":

    main()
