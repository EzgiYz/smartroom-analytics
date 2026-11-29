from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql.functions import col

from sklearn.metrics import (
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    classification_report
)

from spark_utils import (
    create_spark,
    load_csv
)

from evaluation_utils import (
    evaluate_predictions,
    print_metrics
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed"
MODEL_DIR = ROOT / "models"
METRICS_DIR = ROOT / "output/metrics"
OUTPUT_DIR = ROOT / "output/evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# CONFUSION MATRIX
# ==========================================

def plot_confusion_matrix(metrics):

    cm = metrics["confusion_matrix"]

    matrix = [
        [cm["TN"], cm["FP"]],
        [cm["FN"], cm["TP"]]
    ]

    plt.figure(figsize=(7, 6))

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Empty", "Occupied"],
        yticklabels=["Empty", "Occupied"]
    )

    plt.title("Random Forest - Test Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "01_confusion_matrix.png",
        dpi=200
    )

    plt.close()

    print("[OK] Confusion matrix")


# ==========================================
# ROC CURVE
# ==========================================

def plot_roc_curve(y_true, probabilities):

    fpr, tpr, _ = roc_curve(
        y_true,
        probabilities
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"Random Forest (AUC = {roc_auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Independent Test Set")
    plt.legend(loc="lower right")

    plt.xlim(0, 1)
    plt.ylim(0, 1.02)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "02_roc_curve.png",
        dpi=200
    )

    plt.close()

    print("[OK] ROC curve")


# ==========================================
# PRECISION-RECALL CURVE
# ==========================================

def plot_precision_recall(y_true, probabilities):

    precision, recall, _ = precision_recall_curve(
        y_true,
        probabilities
    )

    ap = average_precision_score(
        y_true,
        probabilities
    )

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
        linewidth=2,
        label=f"Random Forest (AP = {ap:.4f})"
    )

    plt.axhline(
        y=y_true.mean(),
        linestyle="--",
        color="gray",
        label="Positive Class Baseline"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend(loc="lower left")

    plt.xlim(0, 1)
    plt.ylim(0, 1.02)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "03_precision_recall_curve.png",
        dpi=200
    )

    plt.close()

    print("[OK] Precision-recall curve")

    return float(ap)


# ==========================================
# MODEL COMPARISON
# ==========================================

def plot_model_comparison(training_metadata):

    results = training_metadata["candidate_results"]

    rows = []

    for model_name, metrics in results.items():

        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc"
        ]:

            rows.append({
                "Model": model_name.replace("_", " ").title(),
                "Metric": metric.upper(),
                "Score": metrics[metric]
            })

    df = pd.DataFrame(rows)

    plt.figure(figsize=(12, 6))

    ax = sns.barplot(
        data=df,
        x="Metric",
        y="Score",
        hue="Model"
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.3f",
            fontsize=9
        )

    plt.ylim(0, 1.10)

    plt.title("Model Comparison - Validation Set")
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metric")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "04_model_comparison.png",
        dpi=200
    )

    plt.close()

    print("[OK] Validation model comparison")


# ==========================================
# FEATURE IMPORTANCE
# ==========================================

def plot_feature_importance(training_metadata):

    values = training_metadata[
        "feature_analysis"
    ]["values"]

    df = pd.DataFrame({
        "Feature": list(values.keys()),
        "Importance": list(values.values())
    })

    df = df.sort_values(
        "Importance",
        ascending=False
    )

    df["ImportancePercent"] = (
        df["Importance"] * 100
    )

    plt.figure(figsize=(9, 6))

    ax = sns.barplot(
        data=df,
        x="ImportancePercent",
        y="Feature",
        color="#4384d5"
    )

    for container in ax.containers:

        ax.bar_label(
            container,
            fmt="%.2f%%",
            padding=4
        )

    plt.xlim(0, 100)

    plt.title("Final Random Forest Feature Importance")
    plt.xlabel("Relative Feature Importance (%)")
    plt.ylabel("Sensor Feature")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "05_feature_importance.png",
        dpi=200
    )

    plt.close()

    print("[OK] Feature importance")


# ==========================================
# ACTUAL VS PREDICTED OVER TIME
# ==========================================

def plot_predictions_over_time(df):

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"]
    )

    df = df.sort_values("date")

    fig, axes = plt.subplots(
        3, 1,
        figsize=(15, 8),
        sharex=True
    )

    axes[0].step(
        df["date"],
        df["Occupancy"],
        where="post"
    )

    axes[0].set_ylabel("Actual")
    axes[0].set_yticks([0, 1])
    axes[0].set_title("Actual Room Occupancy")

    axes[1].step(
        df["date"],
        df["prediction"],
        where="post",
        color="#279a76"
    )

    axes[1].set_ylabel("Predicted")
    axes[1].set_yticks([0, 1])
    axes[1].set_title("Predicted Room Occupancy")

    errors = df[
        df["Occupancy"] != df["prediction"]
    ]

    axes[2].plot(
        df["date"],
        df["occupied_probability"],
        linewidth=0.8
    )

    axes[2].scatter(
        errors["date"],
        errors["occupied_probability"],
        color="red",
        s=20,
        label="Incorrect Predictions"
    )

    axes[2].axhline(
        0.5,
        color="gray",
        linestyle="--"
    )

    axes[2].set_ylabel("Probability")
    axes[2].set_title("Occupied Probability and Errors")
    axes[2].set_xlabel("Date and Time")
    axes[2].legend()

    fig.autofmt_xdate()

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "06_predictions_over_time.png",
        dpi=200
    )

    plt.close()

    print("[OK] Predictions over time")


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    spark = create_spark(
        "SmartRoom-Model-Evaluation"
    )

    predictions = None

    try:

        print("=" * 60)
        print("SMARTROOM ANALYTICS - MODEL EVALUATION")
        print("=" * 60)

        with open(
            METRICS_DIR / "training_metrics.json"
        ) as file:

            training_metadata = json.load(file)

        model_name = training_metadata[
            "selected_model"
        ]

        print(f"Selected model: {model_name}")

        # Load saved pipeline

        model = PipelineModel.load(
            str(MODEL_DIR / "best_model")
        )

        print("[OK] Saved pipeline loaded")

        print("\nPipeline stages:")

        for stage in model.stages:

            print(
                f" - {type(stage).__name__}"
            )

        # Load independent test set

        test = load_csv(
            spark,
            DATA_DIR / "test.csv"
        )

        test_count = test.count()

        assert test_count == 2665, \
            "Unexpected test record count"

        print(f"\nTest records: {test_count}")

        # Generate predictions

        predictions = model.transform(
            test
        ).cache()

        assert predictions.count() == test_count

        metrics = evaluate_predictions(
            predictions
        )

        print_metrics(
            "Independent Test Results",
            metrics
        )

        # Extract probability of Occupied (1)

        result = predictions.withColumn(
            "occupied_probability",
            vector_to_array(
                col("probability")
            )[1]
        ).select(
            "date",
            "Temperature",
            "Humidity",
            "Light",
            "CO2",
            "HumidityRatio",
            "Occupancy",
            "prediction",
            "occupied_probability"
        ).orderBy(
            "date"
        ).toPandas()

        result["Occupancy"] = (
            result["Occupancy"].astype(int)
        )

        result["prediction"] = (
            result["prediction"].astype(int)
        )

        result["correct"] = (
            result["Occupancy"] ==
            result["prediction"]
        )

        y_true = result["Occupancy"]
        y_pred = result["prediction"]

        probabilities = result[
            "occupied_probability"
        ]

        # Majority class baseline

        baseline_accuracy = float(
            (y_true == 0).mean()
        )

        metrics["baseline_accuracy"] = (
            baseline_accuracy
        )

        metrics["correct_predictions"] = int(
            result["correct"].sum()
        )

        metrics["incorrect_predictions"] = int(
            (~result["correct"]).sum()
        )

        print("\n========== BASELINE ==========")

        print(
            "Always-empty baseline: "
            f"{baseline_accuracy:.4f}"
        )

        print(
            "Correct predictions: "
            f"{metrics['correct_predictions']}"
        )

        print(
            "Incorrect predictions: "
            f"{metrics['incorrect_predictions']}"
        )

        # Classification report

        report = classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=["Empty", "Occupied"],
            zero_division=0,
            digits=4
        )

        print("\n========== CLASSIFICATION REPORT ==========")
        print(report)

        with open(
            OUTPUT_DIR / "classification_report.txt",
            "w"
        ) as file:

            file.write(report)

        # Save individual predictions

        result.to_csv(
            OUTPUT_DIR / "test_predictions.csv",
            index=False
        )

        errors = result[
            ~result["correct"]
        ]

        errors.to_csv(
            OUTPUT_DIR / "incorrect_predictions.csv",
            index=False
        )

        print("\nSample test predictions:")

        print(
            result[
                [
                    "date",
                    "Occupancy",
                    "prediction",
                    "occupied_probability"
                ]
            ].head(10).to_string(index=False)
        )

        # Generate evaluation charts

        print("\n========== GENERATING CHARTS ==========")

        plot_confusion_matrix(metrics)

        plot_roc_curve(
            y_true,
            probabilities
        )

        metrics["average_precision"] = (
            plot_precision_recall(
                y_true,
                probabilities
            )
        )

        plot_model_comparison(
            training_metadata
        )

        plot_feature_importance(
            training_metadata
        )

        plot_predictions_over_time(result)

        # Save final evaluation metadata

        evaluation_metadata = {
            "selected_model": model_name,
            "dataset": "test.csv",
            "test_evaluated": True,
            "test_metrics": metrics
        }

        with open(
            METRICS_DIR / "test_metrics.json",
            "w"
        ) as file:

            json.dump(
                evaluation_metadata,
                file,
                indent=4
            )

        print("\n" + "=" * 60)
        print("SUCCESS: Independent model evaluation completed.")
        print("=" * 60)

    finally:

        if predictions is not None:

            predictions.unpersist()

        spark.stop()


if __name__ == "__main__":

    main()
