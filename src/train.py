"""Compare models with cross-validation, pick the best, evaluate it once on the test set, save it.

Run from the repo root:  python -m src.train
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import RANDOM_STATE, load_data, split

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "images"
MODELS = ROOT / "models"


def candidates():
    return {
        "Logistic Regression": Pipeline([("scale", StandardScaler()),
                                         ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE))]),
        "SVM (RBF)": Pipeline([("scale", StandardScaler()),
                               ("clf", CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), ensemble=False))]),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def compare(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in candidates().items():
        s = cross_validate(model, X_train, y_train, cv=cv,
                           scoring=["roc_auc", "recall", "precision", "accuracy"])
        rows.append({"model": name,
                     "cv_roc_auc": s["test_roc_auc"].mean(),
                     "cv_recall": s["test_recall"].mean(),
                     "cv_precision": s["test_precision"].mean(),
                     "cv_accuracy": s["test_accuracy"].mean()})
    return pd.DataFrame(rows).sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)


TARGET_RECALL = 0.97


def pick_threshold(model, X_train, y_train, target_recall=TARGET_RECALL):
    """Highest threshold whose out-of-fold recall on the training set reaches the target.

    Missing a malignant tumour costs far more than a false alarm, so we trade a little
    precision for recall. The threshold is chosen on training data only.
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    for t in np.round(np.arange(0.95, 0.04, -0.01), 2):
        if recall_score(y_train, (oof >= t).astype(int)) >= target_recall:
            return float(t)
    return 0.05


def evaluate(model, X_test, y_test, threshold=0.5):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }, proba, pred


def main():
    IMAGES.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)

    table = compare(X_train, y_train)
    print(table.round(4).to_string(index=False))

    best_name = table.loc[0, "model"]
    threshold = pick_threshold(candidates()[best_name], X_train, y_train)
    best = candidates()[best_name].fit(X_train, y_train)
    default_metrics, _, _ = evaluate(best, X_test, y_test, 0.5)
    metrics, proba, pred = evaluate(best, X_test, y_test, threshold)
    fmt = lambda m: json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
    print(f"\nBest model: {best_name}")
    print("Test, threshold 0.50:", fmt(default_metrics))
    print(f"Test, threshold {threshold:.2f}:", fmt(metrics))

    # Charts
    ax = table.set_index("model")[["cv_roc_auc", "cv_recall", "cv_accuracy"]].plot.barh(figsize=(7, 4))
    ax.set_xlim(0.85, 1.0); ax.set_title("5-fold cross-validation on the training set"); ax.set_xlabel("score")
    ax.set_ylabel(""); ax.legend(["ROC-AUC", "Recall", "Accuracy"], loc="lower left", bbox_to_anchor=(0, -0.35), ncol=3, frameon=False)
    plt.tight_layout(); plt.savefig(IMAGES / "model_comparison.png", dpi=120); plt.close()

    ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["benign", "malignant"]).plot(cmap="Blues")
    plt.title(f"{best_name}: test set (threshold {threshold:.2f})"); plt.tight_layout(); plt.savefig(IMAGES / "confusion_matrix.png", dpi=120); plt.close()

    RocCurveDisplay.from_predictions(y_test, proba, name=best_name)
    plt.title("ROC curve: test set"); plt.tight_layout(); plt.savefig(IMAGES / "roc_curve.png", dpi=120); plt.close()

    clf = best.named_steps["clf"] if hasattr(best, "named_steps") else best
    if hasattr(clf, "coef_"):
        imp = pd.Series(np.abs(clf.coef_[0]), index=X.columns)
        label = "absolute coefficient (scaled features)"
    else:
        imp = pd.Series(clf.feature_importances_, index=X.columns)
        label = "feature importance"
    imp.sort_values().tail(10).plot.barh(figsize=(7, 4))
    plt.title("Top 10 features"); plt.xlabel(label); plt.tight_layout()
    plt.savefig(IMAGES / "top_features.png", dpi=120); plt.close()

    joblib.dump({"model": best, "features": list(X.columns), "name": best_name,
                 "threshold": threshold}, MODELS / "model.joblib")
    (ROOT / "results.json").write_text(json.dumps(
        {"best_model": best_name, "threshold": threshold,
         "test_metrics_threshold_0_5": default_metrics, "test_metrics": metrics,
         "cv_comparison": table.round(4).to_dict(orient="records")}, indent=2))
    print(f"\nSaved model to {MODELS / 'model.joblib'}")


if __name__ == "__main__":
    main()
