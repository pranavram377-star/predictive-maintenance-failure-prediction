"""Feature engineering (pandas). spark_pipeline.py mirrors these definitions."""
import pandas as pd

SENSORS = ["temperature", "vibration", "pressure", "rpm"]
FEATURES = SENSORS + [f"{s}_{k}" for s in SENSORS for k in ("mean24", "std24", "delta6")]
HORIZON = 24

def add_features(df):
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
    g = df.groupby("machine_id")
    for s in SENSORS:
        roll = g[s].rolling(24, min_periods=1)
        df[f"{s}_mean24"] = roll.mean().reset_index(level=0, drop=True)
        df[f"{s}_std24"] = roll.std().reset_index(level=0, drop=True).fillna(0)
        df[f"{s}_delta6"] = g[s].diff(6).fillna(0)
    return df

def add_label(df):
    """1 if a failure occurs within the next HORIZON hours. Rows at the failure hour
    and the final HORIZON hours (outcome unknown) are dropped."""
    future = df.groupby("machine_id")["failure"].transform(
        lambda x: x[::-1].rolling(HORIZON, min_periods=1).max()[::-1].shift(-1))
    remaining = df.groupby("machine_id").cumcount(ascending=False)
    keep = (remaining >= HORIZON) & (df.failure == 0)
    return df[keep].assign(target=future[keep].astype(int))
