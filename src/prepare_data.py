from pathlib import Path
import json

import pandas as pd
import numpy as np

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data/raw"
PROCESSED_DIR = ROOT / "data/processed"
METRICS_DIR = ROOT / "output/metrics"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio"
]

TARGET = "Occupancy"

TRAIN_RATIO = 0.8

# ==========================================
# DATA LOADING
# ==========================================

def load_dataset(filename):

    path = RAW_DIR / filename

    df = pd.read_csv(path, index_col=0)

    df = df.reset_index(drop=True)

    df["date"] = pd.to_datetime(
        df["date"],
        errors="raise"
    )

    for feature in FEATURES:

        df[feature] = pd.to_numeric(
            df[feature],
            errors="raise"
        ).astype("float64")

    assert np.isfinite(
        df[FEATURES].to_numpy()
    ).all(), "Invalid sensor value"

    assert df[TARGET].isin([0, 1]).all(), \
        "Invalid target value"

    df[TARGET] = df[TARGET].astype("int32")

    df = df.sort_values(
        "date",
        kind="stable"
    ).reset_index(drop=True)

    df = df[
        ["date"] + FEATURES + [TARGET]
    ]

    return df


# ==========================================
# DATASET SUMMARY
# ==========================================

def dataset_summary(name, df):

    empty = int((df[TARGET] == 0).sum())
    occupied = int((df[TARGET] == 1).sum())

    summary = {
        "name": name,
        "records": len(df),
        "empty": empty,
        "occupied": occupied,
        "occupied_percentage": round(
            occupied / len(df) * 100, 4
        ),
        "start_date": str(df["date"].min()),
        "end_date": str(df["date"].max())
    }

    print(f"\n========== {name.upper()} ==========")

    print(f"Records: {summary['records']}")
    print(f"Empty: {empty}")
    print(f"Occupied: {occupied}")

    print(
        "Occupied percentage: "
        f"{summary['occupied_percentage']:.2f}%"
    )

    print(f"Start: {summary['start_date']}")
    print(f"End: {summary['end_date']}")

    return summary


# ==========================================
# SAVE PROCESSED DATA
# ==========================================

def save_dataset(df, filename):

    path = PROCESSED_DIR / filename

    df.to_csv(
        path,
        index=False,
        date_format="%Y-%m-%d %H:%M:%S"
    )

    print(f"[OK] Saved: {filename}")


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    print("=" * 60)
    print("SMARTROOM ANALYTICS - DATA PREPARATION")
    print("=" * 60)

    historical = load_dataset(
        "datatraining.txt"
    )

    test = load_dataset(
        "datatest.txt"
    )

    streaming = load_dataset(
        "datatest2.txt"
    )

    split_index = int(
        len(historical) * TRAIN_RATIO
    )

    train = historical.iloc[
        :split_index
    ].copy()

    validation = historical.iloc[
        split_index:
    ].copy()

    # Validate chronological split

    assert train["date"].max() < \
        validation["date"].min(), \
        "Train-validation time overlap"

    assert set(train[TARGET]) == {0, 1}, \
        "Training set must contain both classes"

    assert set(validation[TARGET]) == {0, 1}, \
        "Validation set must contain both classes"

    assert len(train) + len(validation) == \
        len(historical), \
        "Invalid historical split"

    datasets = {
        "train": train,
        "validation": validation,
        "test": test,
        "streaming": streaming
    }

    summaries = []

    for name, df in datasets.items():

        summaries.append(
            dataset_summary(name, df)
        )

        save_dataset(
            df,
            f"{name}.csv"
        )

    # Preserve complete historical dataset
    # for final model training

    save_dataset(
        historical,
        "historical.csv"
    )

    total_records = sum(
        len(df) for df in datasets.values()
    )

    assert total_records == 20560, \
        "Unexpected total record count"

    metadata = {
        "total_records": total_records,
        "features": FEATURES,
        "target": TARGET,
        "split_strategy": "chronological",
        "train_ratio": TRAIN_RATIO,
        "datasets": summaries
    }

    metadata_path = (
        METRICS_DIR / "dataset_metadata.json"
    )

    with open(metadata_path, "w") as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print(f"TOTAL UNIQUE SPLIT RECORDS: {total_records}")
    print("SUCCESS: Data preparation completed.")
    print("=" * 60)


if __name__ == "__main__":

    main()
