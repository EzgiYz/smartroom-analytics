import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType
)

FEATURES = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio"
]

TARGET = "Occupancy"

DATA_SCHEMA = StructType(
    [StructField("date", StringType(), True)]
    + [
        StructField(feature, DoubleType(), True)
        for feature in FEATURES
    ]
    + [StructField(TARGET, DoubleType(), True)]
)


def create_spark(app_name):

    os.environ.setdefault(
        "PYSPARK_PYTHON",
        sys.executable
    )

    os.environ.setdefault(
        "SPARK_LOCAL_IP",
        "127.0.0.1"
    )

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[2]")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark


def load_csv(spark, path):

    return (
        spark.read
        .option("header", True)
        .option("mode", "FAILFAST")
        .schema(DATA_SCHEMA)
        .csv(str(path))
    )
