from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = ROOT / "output/predictions"
CHECKPOINT_DIR = ROOT / "checkpoints/streaming"

METRICS_PATH = ROOT / "output/metrics/streaming_batches.jsonl"
SOURCE_PATH = ROOT / "data/processed/streaming.csv"

FEATURES = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio"
]

REQUIRED_COLUMNS = {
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
}


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--expected-records",
        type=int,
        default=20
    )

    parser.add_argument(
        "--expected-runs",
        type=int,
        default=1
    )

    args = parser.parse_args()

    print("=" * 60)
    print("SMARTROOM - STORAGE INTEGRITY TEST")
    print("=" * 60)

    # ======================================
    # 1. PARQUET FILE VALIDATION
    # ======================================

    files = sorted(
        OUTPUT_DIR.rglob("*.parquet")
    )

    assert files, "No Parquet files found"

    print(f"\nParquet files: {len(files)}")

    total_rows = 0

    for path in files:

        parquet_file = pq.ParquetFile(path)

        rows = parquet_file.metadata.num_rows

        total_rows += rows

        print(
            f"[OK] {path.parent.name}: "
            f"{rows} records"
        )

    assert total_rows == args.expected_records

    # ======================================
    # 2. LOAD PREDICTIONS
    # ======================================

    df = pd.read_parquet(OUTPUT_DIR)

    print("\n========== DATASET SUMMARY ==========")

    print(f"Total records: {len(df)}")
    print(f"Unique events: {df['event_id'].nunique()}")
    print(f"Unique runs: {df['run_id'].nunique()}")
    print(f"Unique batches: {df['batch_id'].nunique()}")

    assert len(df) == args.expected_records

    assert df["run_id"].nunique() == args.expected_runs

    assert REQUIRED_COLUMNS.issubset(df.columns)

    print("[OK] Prediction schema validated")

    # ======================================
    # 3. EVENT UNIQUENESS
    # ======================================

    assert df["event_id"].notna().all()

    assert df["event_id"].is_unique

    assert not df.duplicated(
        subset=[
            "kafka_topic",
            "kafka_partition",
            "kafka_offset"
        ]
    ).any()

    expected_ids = (
        df["run_id"].astype(str)
        + "-"
        + df["sequence"].astype(str)
    )

    assert df["event_id"].eq(expected_ids).all()

    print("[OK] No duplicate event IDs")
    print("[OK] No duplicate Kafka offsets")

    # ======================================
    # 4. PREDICTION VALIDATION
    # ======================================

    assert df["prediction"].isin([0, 1]).all()

    assert df["Occupancy"].isin([0, 1]).all()

    assert df["occupied_probability"].between(
        0, 1
    ).all()

    expected_correct = (
        df["prediction"] == df["Occupancy"]
    )

    assert df["correct"].eq(expected_correct).all()

    expected_status = df["prediction"].map({
        0: "Empty",
        1: "Occupied"
    })

    assert df["room_status"].eq(expected_status).all()

    print("[OK] Prediction values validated")
    print("[OK] Probability values validated")
    print("[OK] Room status validated")
    print("[OK] Correctness flags validated")

    # ======================================
    # 5. SOURCE DATA INTEGRITY
    # ======================================

    source = pd.read_csv(SOURCE_PATH)

    for run_id, run in df.groupby("run_id"):

        run = run.sort_values(
            "sequence"
        ).reset_index(drop=True)

        expected_sequence = list(
            range(1, len(run) + 1)
        )

        assert run["sequence"].tolist() == expected_sequence

        original = source.iloc[
            :len(run)
        ].reset_index(drop=True)

        for feature in FEATURES:

            assert np.allclose(
                run[feature].to_numpy(),
                original[feature].to_numpy(),
                rtol=1e-9,
                atol=1e-12
            ), f"Sensor mismatch: {feature}"

        assert np.array_equal(
            run["Occupancy"].to_numpy(),
            original["Occupancy"].to_numpy()
        )

        actual_dates = pd.to_datetime(
            run["event_time"],
            utc=True
        )

        expected_dates = pd.to_datetime(
            original["date"],
            utc=True
        )

        assert actual_dates.eq(expected_dates).all()

        print(
            f"[OK] Source data integrity: "
            f"{run_id[:8]}..."
        )

    # ======================================
    # 6. CHECKPOINT VALIDATION
    # ======================================

    assert CHECKPOINT_DIR.exists()

    offsets_dir = CHECKPOINT_DIR / "offsets"
    commits_dir = CHECKPOINT_DIR / "commits"

    assert offsets_dir.exists()
    assert commits_dir.exists()

    retained_offsets = {
        int(path.name)
        for path in offsets_dir.iterdir()
        if path.is_file() and path.name.isdigit()
    }

    retained_commits = {
        int(path.name)
        for path in commits_dir.iterdir()
        if path.is_file() and path.name.isdigit()
    }

    assert retained_offsets, "No retained checkpoint offsets"
    assert retained_commits, "No retained checkpoint commits"

    latest_commit = max(retained_commits)
    earliest_offset = min(retained_offsets)
    earliest_commit = min(retained_commits)

    assert latest_commit in retained_offsets

    historical_batches = 0

    for batch_id in df["batch_id"].unique():

        batch_id = int(batch_id)

        assert batch_id <= latest_commit, (
            f"Uncommitted batch: {batch_id}"
        )

        if batch_id >= earliest_offset:
            assert batch_id in retained_offsets, (
                f"Missing offset: {batch_id}"
            )

        if batch_id >= earliest_commit:
            assert batch_id in retained_commits, (
                f"Missing commit: {batch_id}"
            )
        else:
            historical_batches += 1

        folder = OUTPUT_DIR / f"batch_id={batch_id:08d}"

        assert (folder / "_SUCCESS").exists(), (
            f"Incomplete Parquet batch: {batch_id}"
        )

    print(f"[OK] Latest committed batch: {latest_commit}")
    print(f"[OK] Retained offsets: {len(retained_offsets)}")
    print(f"[OK] Retained commits: {len(retained_commits)}")
    print(f"[OK] Historical batches: {historical_batches}")
    print("[OK] Checkpoint retention validation")

    # ======================================
    # 7. BATCH METRICS CONSISTENCY
    # ======================================

    with METRICS_PATH.open() as file:

        metrics = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    unique_metrics = {
        item["batch_id"]: item
        for item in metrics
    }

    for batch_id, batch in df.groupby(
        "batch_id", observed=True
    ):

        report = unique_metrics[int(batch_id)]

        assert report["predictions"] == len(batch)

        assert report["correct_predictions"] == int(
            batch["correct"].sum()
        )

    print("[OK] Batch metrics consistency")

    # ======================================
    # 8. LATENCY VALIDATION
    # ======================================

    assert df["latency_ms"].notna().all()

    assert np.isfinite(
        df["latency_ms"]
    ).all()

    assert (df["latency_ms"] >= 0).all()

    print("[OK] Latency values validated")

    # ======================================
    # 9. FINAL REPORT
    # ======================================

    print("\n========== STORAGE SUMMARY ==========")

    print(f"Records: {len(df)}")

    print(
        f"Correct predictions: "
        f"{int(df['correct'].sum())}"
    )

    print(
        f"Incorrect predictions: "
        f"{int((~df['correct']).sum())}"
    )

    print(
        f"Accuracy: "
        f"{df['correct'].mean():.4f}"
    )

    print(
        f"Average latency: "
        f"{df['latency_ms'].mean():.2f} ms"
    )

    print(
        f"Maximum latency: "
        f"{df['latency_ms'].max():.2f} ms"
    )

    print(
        f"Duplicate metrics entries: "
        f"{len(metrics) - len(unique_metrics)}"
    )

    print("\n" + "=" * 60)
    print("SUCCESS: All storage integrity tests passed.")
    print("=" * 60)


if __name__ == "__main__":

    main()
