# Breast Tumor Classifier: from model to API

An end-to-end machine learning project: compare four scikit-learn models, tune the decision threshold so fewer malignant tumors are missed, and serve the final model through a **FastAPI** service with tests.

![Model comparison](images/model_comparison.png)

## Problem
Given 30 measurements of cell nuclei from a breast mass (digitized fine needle aspirate), predict whether the tumor is **malignant** or **benign**. A missed malignant case (false negative) costs far more than a false alarm, so the project optimizes for **recall** on the malignant class, not only accuracy.

## Data
[Breast Cancer Wisconsin (Diagnostic)](https://scikit-learn.org/stable/datasets/toy_dataset.html#breast-cancer-dataset), bundled with scikit-learn, so no download is needed.
- 569 samples, 30 numeric features, no missing values
- 357 benign, 212 malignant (37%)
- Stratified 80/20 train/test split (`random_state=42`)

## Approach
1. **Model comparison** with 5-fold stratified cross-validation on the training set only: Logistic Regression, SVM (RBF), Random Forest, Gradient Boosting. Scaling lives inside each `Pipeline`, so there is no leakage between folds.
2. **Model choice:** highest cross-validated ROC-AUC. Logistic Regression wins and is also the easiest to explain.
3. **Threshold tuning:** pick the highest probability threshold whose out-of-fold recall on the training set reaches 97%. The test set is not touched for this.
4. **Final evaluation:** the test set is used once.
5. **Serving:** the model and its threshold are saved with `joblib` and loaded by a FastAPI app with input validation.

## Results

Cross-validation (training set, 5 folds):

| Model | ROC-AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|
| **Logistic Regression** | **0.996** | 0.953 | 0.977 | 0.974 |
| SVM (RBF) | 0.995 | 0.959 | 0.977 | 0.976 |
| Gradient Boosting | 0.991 | 0.947 | 0.965 | 0.967 |
| Random Forest | 0.988 | 0.935 | 0.958 | 0.960 |

Test set (114 samples, 42 malignant), Logistic Regression:

| Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Missed malignant |
|---|---|---|---|---|---|---|
| 0.50 (default) | 0.965 | 0.975 | 0.929 | 0.951 | 0.996 | 3 of 42 |
| **0.31 (tuned)** | **0.982** | **0.976** | **0.976** | **0.976** | 0.996 | **1 of 42** |

Tuning the threshold cut missed malignant tumors from 3 to 1 with no extra false alarms (1 in both cases).

| Confusion matrix | ROC curve | Top features |
|---|---|---|
| ![](images/confusion_matrix.png) | ![](images/roc_curve.png) | ![](images/top_features.png) |

## Project structure
```
├── notebooks/breast_cancer_classifier.ipynb   # the full story, with outputs
├── src/
│   ├── data.py      # load data, stratified split
│   ├── train.py     # compare models, tune threshold, evaluate, save model + charts
│   └── api.py       # FastAPI service
├── tests/test_api.py
├── images/          # charts used in this README
├── results.json     # metrics written by train.py
└── requirements.txt
```

## How to run
```bash
git clone https://github.com/mostafanegm74/breast-cancer-ml-api.git
cd breast-cancer-ml-api
pip install -r requirements.txt

python -m src.train          # trains, prints metrics, saves models/model.joblib and charts
pytest -q                    # API tests
uvicorn src.api:app --reload # then open http://127.0.0.1:8000/docs
```

Example request:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"mean radius": 17.99, "mean texture": 10.38, "...": "all 30 features"}}'
```
Response:
```json
{"label": "malignant", "malignant_probability": 1.0, "threshold": 0.31, "model": "Logistic Regression"}
```

## Limits
- 569 samples from a single source; results may not carry over to other populations or lab setups.
- This is a portfolio project, not a medical device.

## Tech
Python, scikit-learn, pandas, matplotlib, FastAPI, pytest

## Author
Mostafa Negm, AI & Machine Learning Engineer
