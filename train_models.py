"""Retrain the diabetes and heart disease models and save them to `saved model/`.

Run:  python train_models.py              (both)
      python train_models.py diabetes     (one of them)

Why: the saved models were pickled with scikit-learn 1.0.2 and loaded under a newer version, which makes
scikit-learn warn that the results "might be invalid" (and can break when the library changes again).
These are the same algorithms as before, trained with the installed version. They are trained on plain
arrays, the way the app calls them, so there is no "X does not have valid feature names" warning either.

Run it again whenever scikit-learn is upgraded. (The Parkinson's model has its own script:
train_parkinsons.py, which also saves the scaler it needs.)
"""
import pickle
import sys
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent

# name -> (dataset file, target column, model builder, saved file)
MODELS = {
    "diabetes": ("diabetes.csv", "Outcome", lambda: SVC(kernel="linear"), "diabetes_model.sav"),
    "heart": ("heart.csv", "target", lambda: LogisticRegression(max_iter=1000), "heart_disease_model.sav"),
}


def load_data(file, target):
    df = pd.read_csv(ROOT / "dataset" / file)
    return df.drop(columns=[target]).to_numpy(), df[target].to_numpy()


def train(name):
    file, target, build, saved = MODELS[name]
    X, y = load_data(file, target)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=2)

    model = build().fit(X_train, y_train)
    print(f"{name}: train accuracy {accuracy_score(y_train, model.predict(X_train)):.3f}, "
          f"test accuracy {accuracy_score(y_test, model.predict(X_test)):.3f} ({len(y_test)} held-out rows)")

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
