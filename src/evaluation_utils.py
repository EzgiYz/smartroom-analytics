from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_predictions(predictions):

    result = predictions.select(
        "Occupancy",
        "prediction"
    ).toPandas()

    y_true = result["Occupancy"].astype(int)
    y_pred = result["prediction"].astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    evaluator = BinaryClassificationEvaluator(
        labelCol="Occupancy",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )

    metrics = {
        "records": len(result),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true, y_pred,
                pos_label=1,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, y_pred,
                pos_label=1,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true, y_pred,
                pos_label=1,
                zero_division=0
            )
        ),

        "roc_auc": float(
            evaluator.evaluate(predictions)
        ),

        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        }
    }

    return metrics


def print_metrics(name, metrics):

    print(f"\n========== {name.upper()} ==========")

    print(f"Records   : {metrics['records']}")
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1 Score  : {metrics['f1']:.4f}")
    print(f"ROC-AUC   : {metrics['roc_auc']:.4f}")

    cm = metrics["confusion_matrix"]

    print("\nConfusion Matrix:")
    print(f"TN: {cm['TN']} | FP: {cm['FP']}")
    print(f"FN: {cm['FN']} | TP: {cm['TP']}")
