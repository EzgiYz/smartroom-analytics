import os
import json

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

spark = (
    SparkSession.builder
    .appName("SmartRoom-Spark-Kafka-Test")
    .master("local[2]")
    .config("spark.driver.memory", "1g")
    .config("spark.sql.shuffle.partitions", "2")
    .config("spark.ui.showConsoleProgress", "false")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

try:

    broker = os.getenv(
        "KAFKA_BOOTSTRAP_SERVERS",
        "127.0.0.1:19092"
    )

    topic = os.getenv(
        "KAFKA_TEST_TOPIC",
        "smartroom-test-events"
    )

    print("=" * 60)
    print("SMARTROOM - SPARK KAFKA CONNECTOR TEST")
    print("=" * 60)

    print(f"Spark version: {spark.version}")
    print(f"Broker: {broker}")
    print(f"Topic: {topic}")

    df = (
        spark.read
        .format("kafka")
        .option("kafka.bootstrap.servers", broker)
        .option("subscribe", topic)
        .option("startingOffsets", "earliest")
        .option("endingOffsets", "latest")
        .load()
    )

    print("\n========== KAFKA SCHEMA ==========")

    df.printSchema()

    messages = df.select(
        col("value").cast("string").alias("message"),
        "partition",
        "offset",
        "timestamp"
    )

    rows = messages.orderBy(
        "partition", "offset"
    ).collect()

    print(f"\nKafka records: {len(rows)}")

    sensor_count = 0

    for row in rows:

        event = json.loads(row["message"])

        if "Temperature" in event and "event_id" in event:

            sensor_count += 1

        print(
            f"Partition: {row['partition']} | "
            f"Offset: {row['offset']} | "
            f"Message: {row['message']}"
        )

    print(f"\nSensor events: {sensor_count}")

    assert sensor_count >= 5, \
        "Expected at least 5 sensor events"

    print("\n" + "=" * 60)
    print("SUCCESS: Spark can read Kafka messages.")
    print("=" * 60)

finally:

    spark.stop()
