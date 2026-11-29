from pathlib import Path
import json
import time

from pyspark.ml import Pipeline

from pyspark.ml.feature import (
    Imputer,
    VectorAssembler,
    StandardScaler
)

from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier
)

from spark_utils import (
    FEATURES,
    TARGET,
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

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


# ==========================================
# PREPROCESSING STAGES
# ==========================================

def create_preprocessing():

    imputed_columns = [
        f"{feature}_imputed"
        for feature in FEATURES
    ]

    imputer = Imputer(
        inputCols=FEATURES,
        outputCols=imputed_columns,
        strategy="median"
    )

    assembler = VectorAssembler(
        inputCols=imputed_columns,
        outputCol="raw_features",
        handleInvalid="error"
    )

    return imputer, assembler


# ==========================================
# LOGISTIC REGRESSION PIPELINE
# ==========================================

def logistic_regression_pipeline():

    imputer, assembler = create_preprocessing()

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=True,
        withStd=True
    )

    classifier = LogisticRegression(
        featuresCol="features",
        labelCol=TARGET,
        maxIter=100,
        regParam=0.01,
        elasticNetParam=0.0,
        standardization=False
    )

    return Pipeline(
        stages=[
            imputer,
            assembler,
            scaler,
            classifier
        ]
    )


# ==========================================
# RANDOM FOREST PIPELINE
# ==========================================

def random_forest_pipeline():

    imputer, assembler = create_preprocessing()

    classifier = RandomForestClassifier(
        featuresCol="raw_features",
        labelCol=TARGET,
        numTrees=50,
        maxDepth=8,
        seed=SEED
    )

    return Pipeline(
        stages=[
            imputer,
            assembler,
            classifier
        ]
    )


# ==========================================
# TRAIN AND EVALUATE CANDIDATE
# ==========================================

def train_candidate(
    name,
    pipeline,
    train,
    validation
):

    print(f"\nTraining model: {name}")

    start = time.perf_counter()

    model = pipeline.fit(train)

    training_seconds = (
        time.perf_counter() - start
    )

    predictions = model.transform(
        validation
    ).cache()

    try:

        metrics = evaluate_predictions(
            predictions
        )

        metrics["training_seconds"] = round(
            training_seconds, 3
        )

        print_metrics(name, metrics)

        print(
            "Training time: "
            f"{training_seconds:.3f} seconds"
        )

        print("\nSample predictions:")

        predictions.select(
            "date",
            "Light",
            "CO2",
            TARGET,
            "probability",
            "prediction"
        ).show(5, truncate=False)

        model_path = MODEL_DIR / name

        model.write().overwrite().save(
            str(model_path)
        )

        print(f"[OK] Model saved: {model_path}")

        return metrics

    finally:

        predictions.unpersist()


# ==========================================
# MAIN PROCESS
# ==========================================

def main():

    spark = create_spark(
        "SmartRoom-ML-Training"
    )

    print("=" * 60)
    print("SMARTROOM ANALYTICS - MODEL TRAINING")
    print("=" * 60)

    train = None
    validation = None
    historical = None

    try:

        train = load_csv(
            spark,
            DATA_DIR / "train.csv"
        ).cache()

        validation = load_csv(
            spark,
            DATA_DIR / "validation.csv"
        ).cache()

        historical = load_csv(
            spark,
            DATA_DIR / "historical.csv"
        ).cache()

        train_count = train.count()
        validation_count = validation.count()
        historical_count = historical.count()

        assert train_count == 6514
        assert validation_count == 1629
        assert historical_count == 8143

        print(f"Spark version: {spark.version}")
        print(f"Train records: {train_count}")
        print(f"Validation records: {validation_count}")
        print(f"Historical records: {historical_count}")

        print("\nTraining schema:")
        train.printSchema()

        print("\nTraining class distribution:")

        train.groupBy(
            TARGET
        ).count().orderBy(TARGET).show()

        pipelines = {
            "logistic_regression":
                logistic_regression_pipeline(),

            "random_forest":
                random_forest_pipeline()
        }

        results = {}

        for name, pipeline in pipelines.items():

            results[name] = train_candidate(
                name,
                pipeline,
                train,
                validation
            )

        # ==================================
        # MODEL SELECTION
        # ==================================

        best_name = max(
            results,
            key=lambda name: (
                results[name]["f1"],
                results[name]["roc_auc"]
            )
        )

        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)

        print(
            f"{'Model':<25}"
            f"{'Accuracy':>10}"
            f"{'F1':>10}"
            f"{'AUC':>10}"
        )

        for name, metrics in results.items():

            print(
                f"{name:<25}"
                f"{metrics['accuracy']:>10.4f}"
                f"{metrics['f1']:>10.4f}"
                f"{metrics['roc_auc']:>10.4f}"
            )

        print(f"\nSelected model: {best_name}")
        print("Selection criterion: F1, then ROC-AUC")

        # ==================================
        # FINAL MODEL TRAINING
        # ==================================

        print(
            "\nRetraining selected model "
            "on complete historical dataset..."
        )

        start = time.perf_counter()

        final_model = pipelines[
            best_name
        ].fit(historical)

        final_training_seconds = (
            time.perf_counter() - start
        )

        final_path = MODEL_DIR / "best_model"

        final_model.write().overwrite().save(
            str(final_path)
        )

        print(
            f"[OK] Final model saved: {final_path}"
        )

        # ==================================
        # MODEL METADATA
        # ==================================

        classifier = final_model.stages[-1]

        if best_name == "random_forest":

            feature_analysis = {
                "type": "feature_importance",
                "values": {
                    name: float(value)
                    for name, value in zip(
                        FEATURES,
                        classifier.featureImportances
                    )
                }
            }

        else:

            feature_analysis = {
                "type": "standardized_coefficients",
                "values": {
                    name: float(value)
                    for name, value in zip(
                        FEATURES,
                        classifier.coefficients
                    )
                }
            }

        metadata = {
            "spark_version": spark.version,
            "features": FEATURES,
            "target": TARGET,
            "train_records": train_count,
            "validation_records": validation_count,
            "final_training_records": historical_count,
            "selection_criterion": (
                "occupied_f1_then_roc_auc"
            ),
            "candidate_results": results,
            "selected_model": best_name,
            "model_path": "models/best_model",
            "final_training_seconds": round(
                final_training_seconds, 3
            ),
            "feature_analysis": feature_analysis,
            "test_evaluated": False
        }

        metrics_path = (
            METRICS_DIR / "training_metrics.json"
        )

        with open(metrics_path, "w") as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        print("\n========== FEATURE ANALYSIS ==========")

        for name, value in sorted(
            feature_analysis["values"].items(),
            key=lambda item: abs(item[1]),
            reverse=True
        ):

            print(f"{name:<20}: {value:.6f}")

        print("\n" + "=" * 60)
        print("SUCCESS: Model training completed.")
        print(f"Selected model: {best_name}")
        print("Independent test evaluation: PENDING")
        print("=" * 60)

    finally:

        for df in [
            train,
            validation,
            historical
        ]:

            if df is not None:

                df.unpersist()

        spark.stop()


if __name__ == "__main__":

    main()
