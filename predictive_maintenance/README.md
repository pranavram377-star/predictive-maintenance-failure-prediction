# Predictive Maintenance and Failure Prediction

Predicts whether a machine will fail in the next 24 hours from hourly sensor readings.
**The data is synthetic**, so the scores show that the pipeline works, not real-world accuracy.

## Run (Python 3.10+)
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m src.generate_data      # creates SQLite database and CSV
    python -m src.train              # trains, evaluates, saves model and EDA tables
    uvicorn src.api:app              # open http://127.0.0.1:8000 (API docs at /docs)
    python -m pytest -q
    python -m src.spark_pipeline     # optional, needs Java 17+

## Design
- Features: current value, 24 h mean and standard deviation, 6 h change.
- Chronological train/validation/test split with a 24 h gap, to avoid leakage.
- Model and alert threshold are chosen on validation data only.
- Anomaly: any sensor more than 3 standard deviations from healthy training data.
- Health score: 100 x (1 - failure probability). Probabilities are not calibrated.

## Endpoints
GET /api/machines, GET /api/machines/{id}, POST /api/predict, GET /api/metrics
