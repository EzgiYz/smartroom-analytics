from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

PREDICTIONS_DIR = ROOT / "output/predictions"
CHECKPOINT_DIR = ROOT / "checkpoints/streaming"

METRICS_FILE = ROOT / "output/metrics/streaming_batches.jsonl"
TEST_METRICS_FILE = ROOT / "output/metrics/test_metrics.json"


def latest_committed_batch():

    commits = CHECKPOINT_DIR / "commits"

    if not commits.exists():
        return -1

    batch_ids = [
        int(path.name)
        for path in commits.iterdir()
        if path.is_file() and path.name.isdigit()
    ]

    return max(batch_ids, default=-1)


def load_predictions():

    frames = []

    if not PREDICTIONS_DIR.exists():
        return pd.DataFrame()

    committed_batch = latest_committed_batch()

    for folder in sorted(
        PREDICTIONS_DIR.glob("batch_id=*")
    ):

        try:
            batch_id = int(folder.name.split("=")[1])
        except ValueError:
            continue

        if batch_id > committed_batch:
            continue

        if not (folder / "_SUCCESS").exists():
            continue

        files = sorted(folder.glob("*.parquet"))

        for file in files:

            frame = pd.read_parquet(file)
            frame["batch_id"] = batch_id

            frames.append(frame)

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)

    for column in [
        "event_time",
        "sent_at",
        "processed_at",
        "kafka_timestamp"
    ]:

        df[column] = pd.to_datetime(
            df[column],
            utc=True
        )

    return df.sort_values(
        ["sent_at", "sequence"]
    ).reset_index(drop=True)


def load_batch_metrics():

    if not METRICS_FILE.exists():
        return pd.DataFrame()

    committed_batch = latest_committed_batch()

    records = []

    with METRICS_FILE.open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if not line.strip():
                continue

            try:

                item = json.loads(line)

                if int(item["batch_id"]) <= committed_batch:
                    records.append(item)

            except (
                json.JSONDecodeError,
                KeyError,
                ValueError,
                TypeError
            ):
                continue

    if not records:
        return pd.DataFrame()

    return (
        pd.DataFrame(records)
        .drop_duplicates(
            subset=["batch_id"],
            keep="last"
        )
        .sort_values("batch_id")
        .reset_index(drop=True)
    )


def load_test_metrics():

    if not TEST_METRICS_FILE.exists():
        return {}

    with TEST_METRICS_FILE.open(
        encoding="utf-8"
    ) as file:

        return json.load(file)
