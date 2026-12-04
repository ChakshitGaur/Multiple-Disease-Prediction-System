"""Retrain the Parkinson's model and save it to `saved model/parkinsons_model.sav`.

Run:  python train_parkinsons.py

The model is a pipeline: StandardScaler followed by logistic regression, so the app can pass raw measurements
straight to `predict` / `predict_proba`.

The dataset has 195 recordings of only 32 people (about 6 each). A random split would put recordings of the same
person in both the training and the test set and overstate the accuracy, so evaluation here is a 5-fold
cross-validation that keeps every person entirely on one side (grouped by the `name` column). Healthy people are only 25% of the rows, so the classes are
weighted to compensate.
"""
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "parkinsons.csv"
MODEL = ROOT / "saved model" / "parkinsons_model.sav"


def load_data():
    df = pd.read_csv(DATA)
    X = df.drop(columns=["name", "status"]).to_numpy()
    y = df["status"].to_numpy()
    groups = df["name"].str.rsplit("_", n=1).str[0]  # phon_R01_S01_3 -> phon_R01_S01 (one person)
    return X, y, groups


def build_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def main():
    X, y, groups = load_data()

    pred = cross_val_predict(build_model(), X, y, groups=groups, cv=GroupKFold(n_splits=5))
    print("5-fold cross-validation, grouped by person:")
    print(classification_report(y, pred, digits=3))

    model = build_model().fit(X, y)  # the saved model learns from every row
    with open(MODEL, "wb") as f:
        pickle.dump(model, f)
    print(f"saved {MODEL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
