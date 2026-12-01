from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
    IntegerType,
    LongType
)

EVENT_SCHEMA = StructType([

    StructField("event_id", StringType(), True),
    StructField("run_id", StringType(), True),
    StructField("sequence", LongType(), True),
    StructField("room_id", StringType(), True),

    StructField("date", StringType(), True),
    StructField("sent_at", StringType(), True),

    StructField("Temperature", DoubleType(), True),
    StructField("Humidity", DoubleType(), True),
    StructField("Light", DoubleType(), True),
    StructField("CO2", DoubleType(), True),
    StructField("HumidityRatio", DoubleType(), True),

    StructField("Occupancy", IntegerType(), True)

])
