from fastapi.testclient import TestClient

from src.api import app
from src.data import load_data

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict_known_rows():
    X, y = load_data()
    for i in [0, int(y.idxmin())]:  # first row is malignant; idxmin gives a benign row
        r = client.post("/predict", json={"features": X.iloc[i].to_dict()})
        assert r.status_code == 200
        assert r.json()["label"] == ("malignant" if y.iloc[i] == 1 else "benign")


def test_missing_feature_rejected():
    X, _ = load_data()
    feats = X.iloc[0].to_dict()
    feats.pop("mean radius")
    assert client.post("/predict", json={"features": feats}).status_code == 422
