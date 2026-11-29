from pyspark.sql import SparkSession
from pyspark.sql.functions import avg

spark = (
    SparkSession.builder
    .appName("SmartRoom-Environment-Test")
    .master("local[2]")
    .config("spark.driver.memory", "1g")
    .config("spark.sql.shuffle.partitions", "2")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("=" * 50)
print("SMARTROOM ANALYTICS - SPARK TEST")
print("=" * 50)

print(f"Spark version: {spark.version}")
print(f"Spark master : {spark.sparkContext.master}")

data = [
    (22.4, 35.2, 450),
    (23.1, 36.5, 620),
    (24.2, 38.1, 850),
    (21.8, 34.7, 410),
    (23.7, 37.3, 720)
]

columns = ["Temperature", "Humidity", "CO2"]

df = spark.createDataFrame(data, columns)

print("\nSample sensor data:")
df.show()

print("\nAverage sensor values:")
df.select(
    avg("Temperature").alias("AvgTemperature"),
    avg("Humidity").alias("AvgHumidity"),
    avg("CO2").alias("AvgCO2")
).show()

assert df.count() == 5, "Unexpected record count"

print("SUCCESS: Spark is working correctly.")

spark.stop()
