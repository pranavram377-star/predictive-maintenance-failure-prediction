import shutil
import numpy as np
import pytest
from src.features import FEATURES, add_features
from src.generate_data import generate

@pytest.mark.skipif(not shutil.which("java"), reason="Java not installed")
def test_spark_matches_pandas():
    from pyspark.sql import SparkSession
    from src.spark_pipeline import build_features
    df = generate(machines=2, hours=100)
    spark = SparkSession.builder.master("local[1]").getOrCreate()
    got = build_features(spark.createDataFrame(df)).toPandas().sort_values(["machine_id", "timestamp"])
    assert np.allclose(got[FEATURES], add_features(df)[FEATURES], atol=1e-6)
    spark.stop()
