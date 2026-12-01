"""Retrain the Parkinson's model and save it to `saved model/parkinsons_model.sav`.

Run:  python train_parkinsons.py

The model is a pipeline: StandardScaler followed by a linear SVC. The scaler is saved
inside the pipeline, so the app can pass raw measurements straight to `predict`.
(The old model was trained on scaled data but saved without its scaler, so on raw
inputs it predicted "healthy" for every person.)
"""
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "parkinsons.csv"
MODEL = ROOT / "saved model" / "parkinsons_model.sav"


def load_data():
    df = pd.read_csv(DATA)
    X = df.drop(columns=["name", "status"]).to_numpy()
    y = df["status"].to_numpy()
    return X, y


def build_model():
    return make_pipeline(StandardScaler(), SVC(kernel="linear"))


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=2)

    model = build_model().fit(X_train, y_train)
    print(f"train accuracy: {accuracy_score(y_train, model.predict(X_train)):.3f}")
    print(f"test accuracy:  {accuracy_score(y_test, model.predict(X_test)):.3f}  ({len(y_test)} held-out rows)")

    with open(MODEL, "wb") as f:
        pickle.dump(model, f)
    print(f"saved {MODEL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
