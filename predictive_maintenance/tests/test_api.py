from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)
NORMAL = {"temperature": 70, "vibration": 2.5, "pressure": 101, "rpm": 1500}
WORN = {"temperature": 88, "vibration": 5.5, "pressure": 91, "rpm": 1410}

def test_fleet_and_detail():
    fleet = client.get("/api/machines").json()
    assert len(fleet) == 40
    d = client.get(f"/api/machines/{fleet[0]['machine_id']}?hours=72").json()
    assert len(d["history"]) == 72

def test_predict_ranks_worn_above_normal():
    p = lambda r: client.post("/api/predict", json={"readings": [r] * 24}).json()["probability"]
    assert p(WORN) > p(NORMAL)

def test_errors_and_static():
    assert client.get("/api/machines/999").status_code == 404
    assert client.post("/api/predict", json={"readings": [NORMAL]}).status_code == 422
    assert client.get("/").status_code == 200
