"""Synthetic hourly sensor data with gradual degradation before each failure."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "maintenance.db"

def generate(machines=40, hours=2160, seed=42):
    rng = np.random.default_rng(seed)
    frames = []
    for m in range(1, machines + 1):
        wear, failure = np.zeros(hours), np.zeros(hours, int)
        t = int(rng.integers(100, 700))
        while t < hours:
            length = int(rng.integers(48, 120))
            start = max(0, t - length)
            wear[start:t + 1] = np.linspace(0, 1, length + 1)[-(t + 1 - start):]
            failure[t] = 1
            t += int(rng.integers(250, 800))
        noise = lambda s: rng.normal(0, s, hours)
        frames.append(pd.DataFrame({
            "machine_id": m,
            "timestamp": pd.date_range("2026-01-01", periods=hours, freq="h"),
            "temperature": 70 + rng.normal(0, 3) + 18 * wear**1.5 + noise(2.5),
            "vibration": 2.5 + rng.normal(0, .2) + 3 * wear**2 + noise(.35),
            "pressure": 101 - 10 * wear + noise(2),
            "rpm": 1500 - 90 * wear + noise(30),
            "failure": failure}))
    return pd.concat(frames, ignore_index=True)

def main():
    DB.parent.mkdir(exist_ok=True)
    df = generate()
    df["timestamp"] = df.timestamp.astype(str)
    with sqlite3.connect(DB) as con:
        df.to_sql("readings", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX ix_machine_time ON readings(machine_id, timestamp)")
    df.to_csv(DB.with_name("readings.csv"), index=False)
    print(f"{len(df)} rows, {df.failure.sum()} failures")

if __name__ == "__main__":
    main()
