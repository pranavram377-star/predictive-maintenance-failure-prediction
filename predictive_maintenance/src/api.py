"""REST API and dashboard. Run: uvicorn src.api:app --reload"""
import json, sqlite3
from functools import lru_cache
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.features import FEATURES, SENSORS, add_features
from src.generate_data import DB, ROOT

app = FastAPI(title="Predictive Maintenance API")

@lru_cache
def bundle():
    return joblib.load(ROOT / "models" / "model.joblib")

def query(sql, args=()):
    with sqlite3.connect(DB) as con:
        return pd.read_sql(sql, con, params=args)

def score(df):
    b = bundle()
    df = add_features(df)
    df["probability"] = b["model"].predict_proba(df[FEATURES])[:, 1]
    z = pd.DataFrame({s: (df[s] - b["stats"][s]["mean"]) / b["stats"][s]["std"] for s in SENSORS})
    df["anomaly"] = z.abs().max(axis=1) > 3
    return df

def status(p):
    t = bundle()["threshold"]
    if p >= t:
        return "critical", "Inspect now"
    if p >= t / 2:
        return "warning", "Schedule inspection"
    return "healthy", "Routine monitoring"

def summary(row):
    level, action = status(row.probability)
    return {"machine_id": int(row.machine_id), "probability": round(float(row.probability), 4),
            "health": round(100 * (1 - float(row.probability))), "status": level, "action": action}

@app.get("/api/machines")
def machines(at: str | None = None):
    """Fleet status at a point in time (default: latest reading)."""
    at = at or query("SELECT MAX(timestamp) t FROM readings").t[0]
    df = query("SELECT * FROM readings WHERE timestamp <= ? AND timestamp > datetime(?, '-48 hours')", (at, at))
    if df.empty:
        raise HTTPException(404, "No readings at that time")
    latest = score(df).groupby("machine_id").tail(1)
    return sorted((summary(r) for r in latest.itertuples()), key=lambda x: -x["probability"])

@app.get("/api/machines/{machine_id}")
def machine(machine_id: int, hours: int = 168, at: str | None = None):
    hours = min(max(hours, 24), 2160)
    df = query("SELECT * FROM readings WHERE machine_id = ? AND timestamp <= COALESCE(?, '9999') "
               "ORDER BY timestamp DESC LIMIT ?", (machine_id, at, hours + 24))
    if df.empty:
        raise HTTPException(404, "Machine not found")
    out = score(df).tail(hours)
    cols = ["timestamp", *SENSORS, "probability", "anomaly", "failure"]
    return {**summary(out.iloc[-1]), "history": out[cols].to_dict("records")}

class Reading(BaseModel):
    temperature: float = Field(ge=-50, le=300)
    vibration: float = Field(ge=0, le=100)
    pressure: float = Field(ge=0, le=1000)
    rpm: float = Field(ge=0, le=20000)

class PredictRequest(BaseModel):
    readings: list[Reading] = Field(min_length=24, max_length=1000, description="Consecutive hourly readings, oldest first")

@app.post("/api/predict")
def predict(req: PredictRequest):
    df = pd.DataFrame([r.model_dump() for r in req.readings])
    df["machine_id"], df["timestamp"] = 0, range(len(df))
    return summary(score(df).iloc[-1])

@app.get("/api/metrics")
def metrics():
    return json.loads((ROOT / "models" / "metrics.json").read_text())

app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="static")
