import json
import os

from kafka import KafkaProducer


broker = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS",
    "127.0.0.1:19092"
)

topic = os.getenv(
    "KAFKA_TOPIC",
    "smartroom-sensor-events"
)

messages = [
    (
        "Malformed JSON",
        b"this-is-not-valid-json"
    ),
    (
        "Empty JSON object",
        b"{}"
    ),
    (
        "Missing required metadata",
        json.dumps({
            "Temperature": 21.5,
            "Humidity": 30.0,
            "Light": 400.0,
            "CO2": 900.0,
            "HumidityRatio": 0.0045,
            "Occupancy": 1
        }).encode("utf-8")
    )
]

producer = KafkaProducer(
    bootstrap_servers=broker,
    acks="all",
    retries=3,
    request_timeout_ms=10000
)

print("=" * 60)
print("SMARTROOM - INVALID MESSAGE TEST")
print("=" * 60)

try:

    for name, payload in messages:

        metadata = producer.send(
            topic,
            key=b"room-001",
            value=payload
        ).get(timeout=30)

        print(
            f"[SENT] {name} | "
            f"partition={metadata.partition} | "
            f"offset={metadata.offset}"
        )

    producer.flush()

    print("\nInvalid messages sent:", len(messages))
    print("SUCCESS: Invalid test messages acknowledged.")

finally:

    producer.close()
