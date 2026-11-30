from pathlib import Path
from datetime import datetime
import json
import math

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

EVENTS_PATH = (
    ROOT / "output/metrics/producer_received_events.jsonl"
)

DATA_PATH = ROOT / "data/processed/streaming.csv"

FEATURES = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio"
]

REQUIRED_FIELDS = {
    "event_id",
    "run_id",
    "sequence",
    "room_id",
    "date",
    "sent_at",
    "Occupancy",
    *FEATURES
}

print("=" * 60)
print("SMARTROOM ANALYTICS - PRODUCER VALIDATION")
print("=" * 60)

with EVENTS_PATH.open() as file:

    events = [
        json.loads(line)
        for line in file
        if line.strip()
    ]

source = pd.read_csv(DATA_PATH).head(5)

assert len(events) == 5, "Expected 5 events"

event_ids = set()
run_ids = set()

for index, event in enumerate(events):

    assert REQUIRED_FIELDS.issubset(
        event.keys()
    ), "Missing event fields"

    assert event["sequence"] == index + 1

    assert event["room_id"] == "room-001"

    assert event["event_id"] not in event_ids

    event_ids.add(event["event_id"])

    run_ids.add(event["run_id"])

    row = source.iloc[index]

    assert event["date"] == row["date"]

    assert event["Occupancy"] == int(
        row["Occupancy"]
    )

    sent_at = datetime.fromisoformat(
        event["sent_at"]
    )

    assert sent_at.tzinfo is not None

    for feature in FEATURES:

        assert math.isclose(
            event[feature],
            float(row[feature]),
            rel_tol=1e-9,
            abs_tol=1e-12
        ), f"Incorrect sensor value: {feature}"

    print(
        f"[OK] Event {index + 1}: "
        "Schema, metadata and sensor values valid"
    )

assert len(run_ids) == 1

assert len(event_ids) == 5

print("\n" + "=" * 60)
print("Validated events: 5")
print("SUCCESS: All producer tests passed.")
print("=" * 60)
