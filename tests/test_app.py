"""Checks for the form parsing, the saved models and the Streamlit page.

Run:  python -m pytest -q
"""
import pickle
from pathlib import Path

import pandas as pd
import pytest

from validation import parse_inputs

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    with open(ROOT / "saved model" / f"{name}_model.sav", "rb") as f:
        return pickle.load(f)


def dataset(file, target):
    df = pd.read_csv(ROOT / "dataset" / file)
    return df.drop(columns=[c for c in (target, "name") if c in df.columns]).to_numpy(), df[target].to_numpy()


# --- form parsing ---------------------------------------------------------------

def test_parse_inputs_converts_numbers_in_order():
    assert parse_inputs({"a": "1", "b": " 2.5 ", "c": "-3"}) == ([1.0, 2.5, -3.0], [])


def test_parse_inputs_reports_empty_and_non_numeric_fields():
    values, errors = parse_inputs({"Age": "", "BMI": "abc", "Glucose": "120"})
    assert values is None
    assert errors == ["Age: required", "BMI: 'abc' is not a number"]


# --- saved models -----------------------------------------------------------------

def test_parkinsons_model_detects_both_classes_on_raw_inputs():
    X, y = dataset("parkinsons.csv", "status")
    pred = load("parkinsons").predict(X)
    assert set(pred) == {0, 1}  # the old model said "healthy" for everyone
    assert (pred == y).mean() > 0.85


@pytest.mark.parametrize("name,file,target,floor", [
    ("diabetes", "diabetes.csv", "Outcome", 0.75),
    ("heart_disease", "heart.csv", "target", 0.80),
])
def test_other_models_still_predict_sensibly(name, file, target, floor):
    X, y = dataset(file, target)
    assert (load(name).predict(X) == y).mean() > floor


# --- Streamlit page ---------------------------------------------------------------

def run_app():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "disease.py"), default_timeout=60)
    return at.run()


def test_empty_form_shows_a_message_instead_of_crashing(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = run_app()
    at.button[0].click().run()
    assert not at.exception
    assert at.error and "required" in at.error[0].value
    assert not at.success  # no empty green box before a result exists
