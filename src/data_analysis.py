from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data/raw/datatraining.txt"
OUTPUT_DIR = ROOT / "output/eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio"
]

sns.set_theme(style="whitegrid", palette="deep")

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH, index_col=0)

df["date"] = pd.to_datetime(df["date"])

df["RoomStatus"] = df["Occupancy"].map({
    0: "Empty",
    1: "Occupied"
})

print("=" * 60)
print("SMARTROOM ANALYTICS - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print(f"Records: {len(df)}")
print(f"Features: {len(FEATURES)}")

# ==========================================
# 1. CLASS DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

ax = sns.countplot(
    data=df,
    x="RoomStatus",
    hue="RoomStatus",
    order=["Empty", "Occupied"],
    palette=["#64748b", "#279a76"],
    legend=False
)

for container in ax.containers:
    ax.bar_label(container)

plt.title("Room Occupancy Class Distribution")
plt.xlabel("Room Status")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "01_class_distribution.png",
    dpi=200
)
plt.close()

print("[OK] Class distribution")

# ==========================================
# 2. FEATURE DISTRIBUTIONS
# ==========================================

fig, axes = plt.subplots(3, 2, figsize=(14, 12))

axes = axes.flatten()

for i, feature in enumerate(FEATURES):

    sns.histplot(
        data=df,
        x=feature,
        hue="RoomStatus",
        bins=40,
        element="step",
        stat="density",
        common_norm=False,
        ax=axes[i]
    )

    axes[i].set_title(
        f"{feature} Distribution"
    )

axes[5].axis("off")

fig.suptitle(
    "Sensor Feature Distributions by Room Status",
    fontsize=16
)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "02_feature_distributions.png",
    dpi=200
)
plt.close()

print("[OK] Feature distributions")

# ==========================================
# 3. CORRELATION MATRIX
# ==========================================

correlation = df[
    FEATURES + ["Occupancy"]
].corr()

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    square=True
)

plt.title("Sensor Feature Correlation Matrix")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "03_correlation_matrix.png",
    dpi=200
)
plt.close()

correlation.to_csv(
    OUTPUT_DIR / "correlation_matrix.csv"
)

print("[OK] Correlation matrix")

# ==========================================
# 4. FEATURE BOXPLOTS
# ==========================================

fig, axes = plt.subplots(3, 2, figsize=(14, 12))

axes = axes.flatten()

for i, feature in enumerate(FEATURES):

    sns.boxplot(
        data=df,
        x="RoomStatus",
        y=feature,
        hue="RoomStatus",
        order=["Empty", "Occupied"],
        palette=["#64748b", "#279a76"],
        legend=False,
        ax=axes[i]
    )

    axes[i].set_title(
        f"{feature} by Room Status"
    )

axes[5].axis("off")

fig.suptitle(
    "Sensor Feature Comparison and Outliers",
    fontsize=16
)

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "04_feature_boxplots.png",
    dpi=200
)
plt.close()

print("[OK] Feature boxplots")

# ==========================================
# 5. TIME SERIES ANALYSIS
# ==========================================

fig, axes = plt.subplots(
    6, 1,
    figsize=(16, 15),
    sharex=True
)

for i, feature in enumerate(FEATURES):

    axes[i].plot(
        df["date"],
        df[feature],
        linewidth=0.8
    )

    axes[i].set_ylabel(feature)

axes[5].step(
    df["date"],
    df["Occupancy"],
    where="post",
    color="#279a76"
)

axes[5].set_ylabel("Occupancy")
axes[5].set_yticks([0, 1])
axes[5].set_xlabel("Date and Time")

fig.suptitle(
    "Sensor Measurements and Occupancy Over Time",
    fontsize=16
)

fig.autofmt_xdate()

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "05_sensor_time_series.png",
    dpi=200
)
plt.close()

print("[OK] Time series analysis")

# ==========================================
# 6. CO2 VS LIGHT SCATTER PLOT
# ==========================================

plt.figure(figsize=(10, 7))

sns.scatterplot(
    data=df,
    x="Light",
    y="CO2",
    hue="RoomStatus",
    alpha=0.5,
    s=20,
    palette={
        "Empty": "#64748b",
        "Occupied": "#279a76"
    }
)

plt.title("Room Occupancy: Light vs CO2")
plt.xlabel("Light (lux)")
plt.ylabel("CO2 (ppm)")

plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "06_light_co2_scatter.png",
    dpi=200
)
plt.close()

print("[OK] Light and CO2 scatter plot")

# ==========================================
# 7. STATISTICAL ANALYSIS
# ==========================================

group_stats = df.groupby(
    "RoomStatus"
)[FEATURES].agg(["mean", "median", "std"])

group_stats.to_csv(
    OUTPUT_DIR / "class_statistics.csv"
)

print("\n========== CLASS MEANS ==========")

class_means = df.groupby(
    "RoomStatus"
)[FEATURES].mean()

print(class_means.round(4).to_string())

print("\n========== TARGET CORRELATION ==========")

target_corr = correlation[
    "Occupancy"
].drop("Occupancy")

target_corr = target_corr.loc[
    target_corr.abs().sort_values(
        ascending=False
    ).index
]

print(target_corr.round(4).to_string())

# ==========================================
# 8. OUTLIER ANALYSIS (IQR)
# ==========================================

print("\n========== IQR OUTLIER ANALYSIS ==========")

outlier_results = []

for feature in FEATURES:

    q1 = df[feature].quantile(0.25)
    q3 = df[feature].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = df[
        (df[feature] < lower) |
        (df[feature] > upper)
    ]

    count = len(outliers)
    percentage = count / len(df) * 100

    outlier_results.append({
        "feature": feature,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_count": count,
        "outlier_percentage": percentage
    })

    print(
        f"{feature}: {count} "
        f"({percentage:.2f}%)"
    )

pd.DataFrame(outlier_results).to_csv(
    OUTPUT_DIR / "outlier_analysis.csv",
    index=False
)

print("\n" + "=" * 60)
print("SUCCESS: Exploratory data analysis completed.")
print(f"Output directory: {OUTPUT_DIR}")
print("=" * 60)
