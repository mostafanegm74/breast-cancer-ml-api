"""A small FastAPI service that serves the trained model.

Run from the repo root (after `python -m src.train`):
    uvicorn src.api:app --reload
Then open http://127.0.0.1:8000/docs
"""
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"

app = FastAPI(title="Breast tumor classifier", version="1.0")
_bundle = None


def bundle():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, "Model not trained yet. Run: python -m src.train")
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class Measurements(BaseModel):
    features: dict[str, float] = Field(
        ..., description="All 30 measurements, keyed by the scikit-learn feature names "
                         "(e.g. 'mean radius', 'worst texture').")


class Prediction(BaseModel):
    label: str
    malignant_probability: float
    threshold: float
    model: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.post("/predict", response_model=Prediction)
def predict(body: Measurements):
    b = bundle()
    missing = [f for f in b["features"] if f not in body.features]
    if missing:
        raise HTTPException(422, f"Missing features: {missing}")
    row = pd.DataFrame([[body.features[f] for f in b["features"]]], columns=b["features"])
    p = float(b["model"].predict_proba(row)[0, 1])
    threshold = b.get("threshold", 0.5)
    return Prediction(label="malignant" if p >= threshold else "benign",
                      malignant_probability=round(p, 4), threshold=threshold, model=b["name"])
