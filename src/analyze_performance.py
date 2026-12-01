from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from dashboard_data import (
    load_predictions,
    load_batch_metrics,
    load_test_metrics
)


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "output/performance"

METRICS = ROOT / "output/metrics"

OUTPUT.mkdir(parents=True, exist_ok=True)

sns.set_theme(
    style="whitegrid",
    context="notebook"
)

plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300


def save_plot(name):

    plt.tight_layout()

    path = OUTPUT / name

    plt.savefig(
        path,
        bbox_inches="tight"
    )

    plt.close()

    print(f"[OK] Saved: {path.name}")


def distribution_summary(series):

    return {
        "minimum": float(series.min()),
        "maximum": float(series.max()),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std(ddof=0)),
        "p95": float(series.quantile(0.95)),
        "p99": float(series.quantile(0.99))
    }


print("=" * 65)
print("SMARTROOM - FULL PERFORMANCE ANALYSIS")
print("=" * 65)


# ==========================================
# LOAD DATA
# ==========================================

df = load_predictions()

batches = load_batch_metrics()

offline = load_test_metrics()["test_metrics"]

resources = pd.read_csv(
    METRICS / "resource_usage.csv"
)

run_sizes = df.groupby("run_id").size()

full_run_id = run_sizes.idxmax()

run = df[
    df["run_id"] == full_run_id
].sort_values("sequence").copy()

assert len(df) == 10082
assert len(run) == 9752
assert run["event_id"].is_unique
assert df["event_id"].is_unique
assert len(resources) > 0

run_batch_ids = run["batch_id"].unique()

run_batches = batches[
    batches["batch_id"].isin(run_batch_ids)
].copy()

assert len(run_batches) == len(run_batch_ids)

assert run_batches["predictions"].sum() == len(run)

print("\n========== DATA SUMMARY ==========")

print("Total stored records:", len(df))
print("Full dataset run:", full_run_id)
print("Full dataset records:", len(run))
print("Full dataset batches:", len(run_batches))
print("Resource samples:", len(resources))


# ==========================================
# MODEL PERFORMANCE
# ==========================================

y_true = run["Occupancy"]

y_pred = run["prediction"]

probability = run["occupied_probability"]

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

model = {

    "records": len(run),

    "accuracy": accuracy_score(
        y_true, y_pred
    ),

    "precision": precision_score(
        y_true, y_pred, zero_division=0
    ),

    "recall": recall_score(
        y_true, y_pred, zero_division=0
    ),

    "f1": f1_score(
        y_true, y_pred, zero_division=0
    ),

    "roc_auc": roc_auc_score(
        y_true, probability
    ),

    "average_precision": average_precision_score(
        y_true, probability
    ),

    "baseline_accuracy": float(
        y_true.value_counts(
            normalize=True
        ).max()
    ),

    "correct_predictions": int(
        (y_true == y_pred).sum()
    ),

    "incorrect_predictions": int(
        (y_true != y_pred).sum()
    ),

    "confusion_matrix": {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }
}

print("\n========== MODEL PERFORMANCE ==========")

for key, value in model.items():
    print(f"{key}: {value}")

print("\nClassification report:")

print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Empty", "Occupied"],
    digits=4,
    zero_division=0
))


# ==========================================
# LATENCY
# ==========================================

latency = distribution_summary(
    run["latency_ms"]
)

print("\n========== LATENCY (MS) ==========")

for key, value in latency.items():
    print(f"{key}: {value:.4f}")


# ==========================================
# THROUGHPUT
# ==========================================

producer_duration = 504.21

producer_rate = len(run) / producer_duration

processing_seconds = float(
    run_batches["processing_seconds"].sum()
)

active_processing_rate = (
    len(run) / processing_seconds
)

replay_seconds = (
    run["processed_at"].max()
    - run["sent_at"].min()
).total_seconds()

end_to_end_rate = (
    len(run) / replay_seconds
)

throughput = {

    "producer_duration_seconds": producer_duration,

    "producer_events_per_second": producer_rate,

    "batch_processing_seconds": processing_seconds,

    "active_processing_events_per_second":
        active_processing_rate,

    "replay_to_last_processing_seconds":
        replay_seconds,

    "replay_to_last_processing_events_per_second":
        end_to_end_rate,

    "batch_processing_time": distribution_summary(
        run_batches["processing_seconds"]
    ),

    "batch_throughput": distribution_summary(
        run_batches["processing_throughput"]
    ),

    "batches_exceeding_trigger": int(
        (run_batches["processing_seconds"] > 5).sum()
    )
}

print("\n========== THROUGHPUT ==========")

for key, value in throughput.items():
    print(f"{key}: {value}")


# ==========================================
# RESOURCE ANALYSIS
# ==========================================

resource_summary = {

    "samples": len(resources),

    "monitor_duration_seconds": float(
        resources["elapsed_seconds"].max()
    ),

    "full_monitor_window": {

        column: distribution_summary(
            resources[column]
        )

        for column in [

            "cpu_usage_percent",
            "memory_used_mb",
            "memory_usage_percent",
            "swap_used_mb",
            "kafka_rss_mb",
            "spark_rss_mb",
            "dashboard_rss_mb"
        ]
    }
}

resources["timestamp"] = pd.to_datetime(
    resources["timestamp"],
    utc=True
)

active_resources = resources[
    resources["timestamp"].between(
        run["sent_at"].min(),
        run["processed_at"].max()
    )
].copy()

resource_summary["active_replay_samples"] = len(
    active_resources
)

if not active_resources.empty:

    resource_summary["active_replay_window"] = {

        column: distribution_summary(
            active_resources[column]
        )

        for column in [

            "cpu_usage_percent",
            "memory_used_mb",
            "memory_usage_percent",
            "swap_used_mb",
            "kafka_rss_mb",
            "spark_rss_mb",
            "dashboard_rss_mb"
        ]
    }

print("\n========== RESOURCE USAGE ==========")

print(json.dumps(
    resource_summary,
    indent=2
))


# ==========================================
# DATA INTEGRITY
# ==========================================

integrity = {

    "total_stored_records": len(df),

    "unique_events": df["event_id"].nunique(),

    "producer_runs": df["run_id"].nunique(),

    "total_batches": df["batch_id"].nunique(),

    "full_run_records": len(run),

    "missing_full_run_records": 9752 - len(run),

    "duplicate_events": int(
        df["event_id"].duplicated().sum()
    ),

    "duplicate_kafka_offsets": int(
        df.duplicated([
            "kafka_topic",
            "kafka_partition",
            "kafka_offset"
        ]).sum()
    )
}

print("\n========== DATA INTEGRITY ==========")

print(json.dumps(
    integrity,
    indent=2
))


# ==========================================
# SAVE JSON RESULTS
# ==========================================

report = {

    "full_run_id": full_run_id,

    "model_metrics": model,

    "latency_ms": latency,

    "throughput": throughput,

    "resource_usage": resource_summary,

    "data_integrity": integrity
}

with (
    METRICS / "full_performance_metrics.json"
).open("w", encoding="utf-8") as file:

    json.dump(report, file, indent=4)


# ==========================================
# PLOT 1 - CONFUSION MATRIX
# ==========================================

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Empty", "Occupied"],
    yticklabels=["Empty", "Occupied"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Full Streaming Dataset - Confusion Matrix")

save_plot("01_full_confusion_matrix.png")


# ==========================================
# PLOT 2 - ROC CURVE
# ==========================================

fpr, tpr, _ = roc_curve(
    y_true, probability
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC={model['roc_auc']:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Full Streaming Dataset - ROC Curve")
plt.legend()

save_plot("02_full_roc_curve.png")


# ==========================================
# PLOT 3 - PRECISION RECALL CURVE
# ==========================================

precision, recall, _ = precision_recall_curve(
    y_true,
    probability
)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"AP={model['average_precision']:.4f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Full Streaming Dataset - Precision Recall")
plt.legend()

save_plot("03_precision_recall_curve.png")


# ==========================================
# PLOT 4 - MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame({

    "Metric": [
        "Accuracy", "Precision",
        "Recall", "F1 Score", "ROC-AUC"
    ] * 2,

    "Score": [

        offline["accuracy"],
        offline["precision"],
        offline["recall"],
        offline["f1"],
        offline["roc_auc"],

        model["accuracy"],
        model["precision"],
        model["recall"],
        model["f1"],
        model["roc_auc"]
    ],

    "Dataset": [

        "Independent Test"
    ] * 5 + [

        "Full Streaming Replay"
    ] * 5
})

plt.figure(figsize=(11, 6))

ax = sns.barplot(
    data=comparison,
    x="Metric",
    y="Score",
    hue="Dataset"
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=8
    )

plt.ylim(0, 1.12)
plt.title("Offline and Streaming Model Performance")

save_plot("04_model_performance_comparison.png")


# ==========================================
# PLOT 5 - LATENCY DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    run["latency_ms"],
    bins=50
)

plt.axvline(
    latency["mean"],
    linestyle="--",
    label="Mean"
)

plt.axvline(
    latency["p95"],
    color="orange",
    linestyle="--",
    label="P95"
)

plt.axvline(
    latency["p99"],
    color="red",
    linestyle="--",
    label="P99"
)

plt.xlabel("Event Latency (ms)")
plt.title("Streaming Event Latency Distribution")
plt.legend()

save_plot("05_latency_distribution.png")


# ==========================================
# PLOT 6 - BATCH PROCESSING TIME
# ==========================================

plt.figure(figsize=(13, 5))

plt.plot(
    run_batches["batch_id"],
    run_batches["processing_seconds"],
    label="Processing Duration"
)

plt.axhline(
    5,
    linestyle="--",
    color="red",
    label="Trigger Interval"
)

plt.xlabel("Micro-batch ID")
plt.ylabel("Seconds")
plt.title("Micro-batch Processing Duration")
plt.legend()

save_plot("06_batch_processing_duration.png")


# ==========================================
# PLOT 7 - THROUGHPUT
# ==========================================

plt.figure(figsize=(13, 5))

plt.plot(
    run_batches["batch_id"],
    run_batches["processing_throughput"],
    label="Active Batch Processing"
)

plt.axhline(
    producer_rate,
    color="orange",
    linestyle="--",
    label="Average Producer Rate"
)

plt.xlabel("Micro-batch ID")
plt.ylabel("Events per Second")
plt.title("Streaming Processing Throughput")
plt.legend()

save_plot("07_streaming_throughput.png")


# ==========================================
# PLOT 8 - CPU
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    resources["elapsed_seconds"],
    resources["cpu_usage_percent"]
)

plt.xlabel("Elapsed Time (seconds)")
plt.ylabel("CPU Usage (%)")
plt.title("WSL CPU Utilization")

save_plot("08_cpu_usage.png")


# ==========================================
# PLOT 9 - MEMORY
# ==========================================

plt.figure(figsize=(12, 5))

plt.plot(
    resources["elapsed_seconds"],
    resources["memory_usage_percent"]
)

plt.xlabel("Elapsed Time (seconds)")
plt.ylabel("RAM Usage (%)")
plt.title("WSL Memory Utilization")
plt.ylim(0, 100)

save_plot("09_memory_usage.png")


# ==========================================
# PLOT 10 - SERVICE MEMORY
# ==========================================

plt.figure(figsize=(12, 6))

for column, label in [

    ("kafka_rss_mb", "Kafka"),
    ("spark_rss_mb", "Spark JVM"),
    ("dashboard_rss_mb", "Dashboard")

]:

    plt.plot(
        resources["elapsed_seconds"],
        resources[column],
        label=label
    )

plt.xlabel("Elapsed Time (seconds)")
plt.ylabel("Main Process RSS (MiB)")
plt.title("Service Memory Consumption")
plt.legend()

save_plot("10_service_memory.png")


# ==========================================
# PLOT 11 - OCCUPANCY TIMELINE
# ==========================================

plt.figure(figsize=(15, 5))

plt.step(
    run["sequence"],
    y_true,
    where="post",
    label="Actual",
    alpha=0.7
)

plt.step(
    run["sequence"],
    y_pred,
    where="post",
    label="Predicted",
    alpha=0.7
)

plt.yticks(
    [0, 1],
    ["Empty", "Occupied"]
)

plt.xlabel("Sensor Record Sequence")
plt.title("Full Dataset Occupancy Timeline")
plt.legend()

save_plot("11_full_occupancy_timeline.png")


# ==========================================
# EXPORT ERRORS AND TABLES
# ==========================================

run[
    run["Occupancy"] != run["prediction"]
].to_csv(

    OUTPUT / "misclassified_events.csv",
    index=False
)

run_batches.to_csv(

    OUTPUT / "full_run_batch_metrics.csv",
    index=False
)

comparison.to_csv(

    OUTPUT / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("SUCCESS: Full performance analysis completed.")
print("=" * 65)

print(f"Plots directory: {OUTPUT}")

print(
    "Metrics file:",
    METRICS / "full_performance_metrics.json"
)
