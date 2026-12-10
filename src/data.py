"""Load the Breast Cancer Wisconsin (Diagnostic) data that ships with scikit-learn."""
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42


def load_data():
    """Return features X (DataFrame) and target y (1 = malignant, 0 = benign)."""
    raw = load_breast_cancer(as_frame=True)
    X = raw.data
    # scikit-learn codes malignant as 0; flip it so the positive class is the one we care about.
    y = (raw.target == 0).astype(int).rename("malignant")
    return X, y


def split(X, y, test_size=0.2):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


FEATURES = list(load_breast_cancer().feature_names)
