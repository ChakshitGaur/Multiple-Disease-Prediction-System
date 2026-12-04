"""Checks for the form parsing, the saved models and the Streamlit page.

Run:  python -m pytest -q
"""
from pathlib import Path

import pandas as pd
import pytest

from modelio import load_model
from validation import parse_inputs

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    return load_model(ROOT / "saved model" / f"{name}_model.skops")


def dataset(file, target):
    df = pd.read_csv(ROOT / "dataset" / file)
    return df.drop(columns=[c for c in (target, "name") if c in df.columns]).to_numpy(), df[target].to_numpy()


# --- form parsing ---------------------------------------------------------------

def test_parse_inputs_converts_numbers_in_order():
    assert parse_inputs({"a": "1", "b": " 2.5 ", "c": "-3"}) == ([1.0, 2.5, -3.0], [])


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf", "1e999", "NaN"])
def test_parse_inputs_rejects_non_finite_numbers(bad):
    values, errors = parse_inputs({"x": bad})
    assert values is None and "finite" in errors[0]


def test_parse_inputs_accepts_decimal_comma_but_not_thousands_separators():
    assert parse_inputs({"x": "1,5"}) == ([1.5], [])
    assert parse_inputs({"x": "1,000.5"})[0] is None


def test_parse_inputs_enforces_limits():
    limits = {"Age": (1, 120)}
    assert parse_inputs({"Age": "120"}, limits) == ([120.0], [])
    for bad in ("0", "121", "-5"):
        values, errors = parse_inputs({"Age": bad}, limits)
        assert values is None and "outside the allowed range" in errors[0]


def test_parse_inputs_reports_empty_and_non_numeric_fields():
    values, errors = parse_inputs({"Age": "", "BMI": "abc", "Glucose": "120"})
    assert values is None
    assert errors == ["Age: required", "BMI: 'abc' is not a number"]


# --- saved models -----------------------------------------------------------------

def test_parkinsons_model_detects_both_classes_on_raw_inputs():
    X, y = dataset("parkinsons.csv", "status")
    pred = load("parkinsons").predict(X)
    assert set(pred) == {0, 1}  # the old model said "healthy" for everyone
    assert (pred == y).mean() > 0.80


@pytest.mark.parametrize("name", ["diabetes", "heart_disease", "parkinsons"])
def test_models_load_and_predict_without_any_warning(name):
    """A model saved by another scikit-learn version, or fitted with column names, makes scikit-learn warn
    ("results might be invalid" / "X does not have valid feature names"). Retrain with train_models.py or
    train_parkinsons.py if this fails after a scikit-learn upgrade."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning at all fails the test
        model = load(name)
        features = {"diabetes": 8, "heart_disease": 13, "parkinsons": 22}[name]
        model.predict([[1.0] * features])  # a plain list of numbers, exactly how the app calls it


def test_all_models_give_probabilities():
    for name, n in (("diabetes", 8), ("heart_disease", 13), ("parkinsons", 22)):
        proba = load(name).predict_proba([[1.0] * n])[0]
        assert abs(proba.sum() - 1) < 1e-9


@pytest.mark.parametrize("name,file,target,floor", [
    ("diabetes", "diabetes.csv", "Outcome", 0.72),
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


DIABETES = {"Number of Pregnancies": "6", "Glucose Level": "148", "Blood Pressure value": "72",
            "Skin Thickness value": "35", "Insulin Level": "0", "BMI value": "33.6",
            "Diabetes Pedigree Function value": "0.627", "Age of the Person": "50"}


def by_label(elements, label):
    return next(e for e in elements if e.label == label)


def fill(at, values):
    for label, value in values.items():
        by_label(at.text_input, label).input(value)


def run_page(monkeypatch, page):
    """Run the app on a given sidebar page (the sidebar menu is a custom component, so stub it)."""
    import streamlit_option_menu
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(streamlit_option_menu, "option_menu", lambda *a, **k: page)
    return run_app()


@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_non_finite_input_shows_a_message_instead_of_crashing(monkeypatch, bad):
    at = run_page(monkeypatch, "Diabetes Prediction")
    for box in at.text_input:
        box.input(bad)
    at.button[0].click().run()
    assert not at.exception
    assert at.error and "finite" in at.error[0].value


def test_diabetes_valid_input_gives_a_result(monkeypatch):
    at = run_page(monkeypatch, "Diabetes Prediction")
    fill(at, DIABETES)
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert at.success[0].value.startswith(("The person is diabetic", "The person is not diabetic"))
    assert "estimated probability" in at.success[0].value


def test_diabetes_out_of_range_input_is_rejected(monkeypatch):
    at = run_page(monkeypatch, "Diabetes Prediction")
    fill(at, {**DIABETES, "Age of the Person": "500"})
    at.button[0].click().run()
    assert not at.success and "outside the allowed range" in at.error[0].value


def test_heart_page_requires_every_choice_and_then_predicts(monkeypatch):
    at = run_page(monkeypatch, "Heart Disease Prediction")
    at.button[0].click().run()
    assert not at.exception and not at.success
    assert "Sex: required" in at.error[0].value

    for label, value in {"Age": "63", "Resting Blood Pressure": "145", "Serum Cholestoral in mg/dl": "233",
                         "Maximum Heart Rate achieved": "150", "ST depression induced by exercise": "2.3"}.items():
        by_label(at.text_input, label).input(value)
    for label, value in {"Sex": "Male", "Chest Pain types": "Asymptomatic", "Fasting Blood Sugar > 120 mg/dl": "Yes",
                         "Resting Electrocardiographic results": "Normal", "Exercise Induced Angina": "No",
                         "Slope of the peak exercise ST segment": "Upsloping",
                         "Major vessels colored by flourosopy": "0", "Thalassemia (thal)": "Normal"}.items():
        by_label(at.selectbox, label).select(value)
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert at.success[0].value.startswith("The person") and "estimated probability" in at.success[0].value


def test_diabetes_zero_means_not_measured(monkeypatch):
    """Insulin 0 / skin thickness 0 are 'missing' in the data, so they must not be treated as real readings."""
    model = load("diabetes")
    filled = [6, 148, 72, 35, float("nan"), 33.6, 0.627, 50]
    assert model.predict_proba([filled]).shape == (1, 2)  # NaN is handled by the pipeline's imputer
    at = run_page(monkeypatch, "Diabetes Prediction")
    fill(at, {**DIABETES, "Insulin Level": "0", "Skin Thickness value": "0"})
    at.button[0].click().run()
    assert not at.exception and not at.error and at.success


def test_parkinsons_page_rejects_non_numbers(monkeypatch):
    at = run_page(monkeypatch, "Parkinsons Prediction")
    for box in at.text_input:
        box.input("abc")
    at.button[0].click().run()
    assert not at.exception and "not a number" in at.error[0].value


def test_result_stays_while_inputs_are_unchanged_and_clears_when_edited(monkeypatch):
    at = run_page(monkeypatch, "Diabetes Prediction")
    fill(at, DIABETES)
    at.button[0].click().run()
    assert at.success
    at.run()  # an unrelated rerun keeps the result
    assert at.success
    by_label(at.text_input, "Age of the Person").input("51").run()
    assert not at.success  # the old result no longer matches what is on screen


def test_missing_model_file_shows_an_error(monkeypatch, tmp_path):
    import shutil

    import streamlit as st
    st.cache_resource.clear()  # models loaded by earlier tests are cached for the whole process
    shutil.copytree(ROOT, tmp_path / "app", ignore=shutil.ignore_patterns(".git", "__pycache__", "*.skops"))
    monkeypatch.chdir(tmp_path / "app")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(tmp_path / "app" / "disease.py"), default_timeout=60).run()
    assert not at.exception
    assert at.error and "Could not load the saved models" in at.error[0].value
    st.cache_resource.clear()


def test_model_loader_refuses_pickles_and_unexpected_types(tmp_path):
    import os
    import pickle

    class Evil:
        def __reduce__(self):  # would run a command if the file were unpickled
            return (os.system, (f"touch {tmp_path / 'pwned'}",))

    bad = tmp_path / "bad.skops"
    bad.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(Exception):
        load_model(bad)
    assert not (tmp_path / "pwned").exists()

    import skops.io as sio
    from sklearn.feature_extraction.text import TfidfVectorizer  # fine in skops, but not on our allowlist
    odd = tmp_path / "odd.skops"
    sio.dump(TfidfVectorizer(dtype=float, tokenizer=str.split, token_pattern=None), odd)
    with pytest.raises(ValueError, match="unexpected types"):
        load_model(odd)


def test_parkinsons_page_warns_about_low_reliability(monkeypatch):
    at = run_page(monkeypatch, "Parkinsons Prediction")
    assert at.warning and "Low reliability" in at.warning[0].value
