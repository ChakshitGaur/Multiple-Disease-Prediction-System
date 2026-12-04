"""Retrain the diabetes and heart disease models and save them to `saved model/`.

Run:  python train_models.py              (both)
      python train_models.py diabetes     (one of them)

Both models are scikit-learn pipelines ending in logistic regression, so the app can show a probability.
Diabetes: in the Pima dataset a 0 in Glucose, BloodPressure, SkinThickness, Insulin or BMI means "not measured"
(374 of 768 Insulin values are 0). Those zeros are turned into missing values and filled with the median by
the pipeline, instead of being learned as real readings. The app does the same for what the user types.

Run it again whenever scikit-learn is upgraded: a model pickled by another version makes scikit-learn warn.
(The Parkinson's model has its own script: train_parkinsons.py.)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent

# columns where 0 really means "missing" (indices into the diabetes feature order)
DIABETES_ZERO_AS_MISSING = [1, 2, 3, 4, 5]  # Glucose, BloodPressure, SkinThickness, Insulin, BMI


def zeros_to_nan(X):
    X = np.array(X, dtype=float)
    for i in DIABETES_ZERO_AS_MISSING:
        X[:, i] = np.where(X[:, i] == 0, np.nan, X[:, i])
    return X


def diabetes_model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))


def heart_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


# name -> (dataset file, target column, model builder, saved file, preprocessing of the raw features)
MODELS = {
    "diabetes": ("diabetes.csv", "Outcome", diabetes_model, "diabetes_model.sav", zeros_to_nan),
    "heart": ("heart.csv", "target", heart_model, "heart_disease_model.sav", lambda X: np.array(X, dtype=float)),
}


def load_data(file, target):
    df = pd.read_csv(ROOT / "dataset" / file).drop_duplicates()  # heart.csv has one repeated row
    return df.drop(columns=[target]).to_numpy(), df[target].to_numpy()


def train(name):
    file, target, build, saved, prepare = MODELS[name]
    X, y = load_data(file, target)
    X = prepare(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=2)

    model = build().fit(X_train, y_train)
    print(f"{name}: train accuracy {accuracy_score(y_train, model.predict(X_train)):.3f}, "
          f"test accuracy {accuracy_score(y_test, model.predict(X_test)):.3f} ({len(y_test)} held-out rows)")
    print(classification_report(y_test, model.predict(X_test), digits=3))
    cv = cross_val_score(build(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=2), scoring="recall")
    print(f"  5-fold cross-validated recall (share of sick people caught): {cv.mean():.3f} +/- {cv.std():.3f}")

    model = build().fit(X, y)  # the saved model learns from every row
    path = ROOT / "saved model" / saved
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  saved {path.relative_to(ROOT)} (scikit-learn {sklearn.__version__})")


def main(names):
    unknown = [n for n in names if n not in MODELS]
    if unknown:
        sys.exit(f"Unknown model(s): {', '.join(unknown)}. Choose from: {', '.join(MODELS)}")
    for name in names or MODELS:
        train(name)


if __name__ == "__main__":
    main(sys.argv[1:])
