from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"

FILES = {
    "Training": ("datatraining.txt", 8143),
    "Testing": ("datatest.txt", 2665),
    "Streaming": ("datatest2.txt", 9752)
}

FEATURES = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio"
]

EXPECTED_COLUMNS = [
    "date",
    *FEATURES,
    "Occupancy"
]

print("=" * 60)
print("SMARTROOM ANALYTICS - DATASET VALIDATION")
print("=" * 60)

total_records = 0

for name, (filename, expected_count) in FILES.items():

    path = DATA_DIR / filename

    assert path.exists(), f"Missing file: {filename}"

    df = pd.read_csv(path, index_col=0)

    print(f"\n========== {name.upper()} ==========")
    print(f"File: {filename}")
    print(f"Records: {len(df)}")
    print(f"Columns: {len(df.columns)}")

    assert list(df.columns) == EXPECTED_COLUMNS, \
        "Unexpected columns"

    assert len(df) == expected_count, \
        "Unexpected record count"

    assert df["Occupancy"].isin([0, 1]).all(), \
        "Invalid target values"

    dates = pd.to_datetime(df["date"], errors="coerce")

    numeric = df[FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    invalid_numeric = (
        ~np.isfinite(numeric.to_numpy())
    ).sum()

    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(f"Invalid dates: {dates.isna().sum()}")
    print(f"Invalid numeric values: {invalid_numeric}")
    print(f"Start date: {dates.min()}")
    print(f"End date: {dates.max()}")
    print(f"Chronological order: {dates.is_monotonic_increasing}")

    assert dates.notna().all(), "Invalid dates detected"

    assert invalid_numeric == 0, \
        "Invalid sensor values detected"

    print("\nTarget distribution:")

    for label in [0, 1]:

        count = int((df["Occupancy"] == label).sum())
        percentage = count / len(df) * 100
        status = "Empty" if label == 0 else "Occupied"

        print(
            f"{status} ({label}): "
            f"{count} ({percentage:.2f}%)"
        )

    print("\nSensor statistics:")
    print(df[FEATURES].describe().round(4).to_string())

    total_records += len(df)

    print(f"\nSUCCESS: {name} dataset validated.")

assert total_records == 20560, \
    "Unexpected total record count"

print("\n" + "=" * 60)
print(f"TOTAL RECORDS: {total_records}")
print("SUCCESS: All datasets validated.")
print("=" * 60)
