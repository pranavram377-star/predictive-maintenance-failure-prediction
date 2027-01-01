"""EDA, time-based split, model comparison, evaluation. Run: python -m src.train"""
import json, sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, precision_recall_curve,
                             confusion_matrix)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.features import FEATURES, SENSORS, HORIZON, add_features, add_label
from src.generate_data import DB, ROOT

def split(df):
    """Chronological 70/15/15 split with a HORIZON gap so labels do not leak."""
    t = pd.to_datetime(df.timestamp)
    a, b = t.quantile(.70), t.quantile(.85)
    gap = pd.Timedelta(hours=HORIZON)
    return df[t <= a - gap], df[(t > a) & (t <= b - gap)], df[t > b]

def main():
    with sqlite3.connect(DB) as con:
        raw = pd.read_sql("SELECT * FROM readings", con)
    data = add_label(add_features(raw))
    train, valid, test = split(data)
    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(100, min_samples_leaf=20, class_weight="balanced", n_jobs=-1, random_state=1),
        "gradient_boosting": HistGradientBoostingClassifier(max_depth=4, learning_rate=.05, random_state=1),
    }
    scores = {}
    for name, model in models.items():
        model.fit(train[FEATURES], train.target)
        scores[name] = average_precision_score(valid.target, model.predict_proba(valid[FEATURES])[:, 1])
    best = max(scores, key=scores.get)  # chosen on validation, never on test
    model = models[best]
    p, r, th = precision_recall_curve(valid.target, model.predict_proba(valid[FEATURES])[:, 1])
    threshold = float(th[np.argmax((2 * p * r / (p + r + 1e-9))[:-1])])
    prob = model.predict_proba(test[FEATURES])[:, 1]
    pred = prob >= threshold
    metrics = {
        "model": best, "threshold": threshold, "validation_pr_auc": scores,
        "accuracy": accuracy_score(test.target, pred),
        "precision": precision_score(test.target, pred),
        "recall": recall_score(test.target, pred),
        "f1": f1_score(test.target, pred),
        "roc_auc": roc_auc_score(test.target, prob),
        "confusion_matrix": confusion_matrix(test.target, pred).tolist(),
        "positive_rate": float(test.target.mean()),
    }
    stats = {s: {"mean": float(train[s][train.target == 0].mean()),
                 "std": float(train[s][train.target == 0].std())} for s in SENSORS}
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "stats": stats}, ROOT / "models" / "model.joblib")
    (ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    data[SENSORS + ["target"]].describe().to_csv(ROOT / "models" / "eda_summary.csv")
    data[SENSORS + ["target"]].corr().to_csv(ROOT / "models" / "eda_correlation.csv")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
