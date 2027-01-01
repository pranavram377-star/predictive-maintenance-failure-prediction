"""PySpark version of the feature workflow. Needs Java 17+.
Run: python -m src.spark_pipeline"""
from pyspark.sql import SparkSession, Window, functions as F
from src.features import SENSORS
from src.generate_data import ROOT

def build_features(df):
    order = Window.partitionBy("machine_id").orderBy("timestamp")
    last24 = order.rowsBetween(-23, 0)
    cols = ["*"]
    for s in SENSORS:
        cols += [F.avg(s).over(last24).alias(f"{s}_mean24"),
                 F.coalesce(F.stddev_samp(s).over(last24), F.lit(0.0)).alias(f"{s}_std24"),
                 F.coalesce(F.col(s) - F.lag(s, 6).over(order), F.lit(0.0)).alias(f"{s}_delta6")]
    return df.select(cols)

def main():
    spark = SparkSession.builder.master("local[*]").appName("maintenance").getOrCreate()
    raw = spark.read.csv(str(ROOT / "data" / "readings.csv"), header=True, inferSchema=True)
    out = build_features(raw)
    out.write.mode("overwrite").parquet(str(ROOT / "data" / "features_spark"))
    print("Wrote", out.count(), "rows")
    spark.stop()

if __name__ == "__main__":
    main()
