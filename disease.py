"""Multiple Disease Prediction System - a Streamlit app for diabetes, heart disease and Parkinson's.

Author: Chakshit Gaur

Every page is described by data (the PAGES table below): its input fields, their allowed ranges and the saved
model it uses. One generic function draws the form, validates it and shows the result.
"""
from pathlib import Path

import streamlit as st
from streamlit_option_menu import option_menu

from modelio import load_model as read_model
from validation import parse_inputs

MODEL_DIR = Path(__file__).resolve().parent / 'saved model'
DISCLAIMER = 'Educational tool only - not a medical diagnosis. Please consult a healthcare professional.'


# --- field descriptions ---------------------------------------------------------------------------------
def num(label, low=None, high=None):
    """A free-text number field, optionally limited to low..high."""
    return {'label': label, 'limits': None if low is None else (low, high)}


def pick(label, options):
    """A dropdown of readable options; the model gets the numeric code behind the chosen option."""
    return {'label': label, 'options': options}


YES_NO = {'No': 0, 'Yes': 1}

PAGES = {
    'Diabetes Prediction': {
        'title': 'Diabetes Prediction using ML',
        'button': 'Diabetes Test Result',
        'model': 'diabetes_model.skops',
        'columns': 3,
        'positive': 'The person is diabetic',
        'negative': 'The person is not diabetic',
        # in the dataset a 0 here means "not measured": Glucose, BloodPressure, SkinThickness, Insulin, BMI
        'zero_is_missing': {1, 2, 3, 4, 5},
        'fields': [
            num('Number of Pregnancies', 0, 20), num('Glucose Level', 1, 600), num('Blood Pressure value', 1, 300),
            num('Skin Thickness value', 0, 100), num('Insulin Level', 0, 1000), num('BMI value', 1, 100),
            num('Diabetes Pedigree Function value', 0, 3), num('Age of the Person', 1, 120),
        ],
    },
    'Heart Disease Prediction': {
        'title': 'Heart Disease Prediction using ML',
        'button': 'Heart Disease Test Result',
        'model': 'heart_disease_model.skops',
        'columns': 3,
        'positive': 'The person is having heart disease',
        'negative': 'The person does not have any heart disease',
        'zero_is_missing': set(),
        'fields': [
            num('Age', 1, 120),
            pick('Sex', {'Female': 0, 'Male': 1}),
            pick('Chest Pain types', {'Typical angina': 0, 'Atypical angina': 1, 'Non-anginal pain': 2,
                                      'Asymptomatic': 3}),
            num('Resting Blood Pressure', 50, 300),
            num('Serum Cholestoral in mg/dl', 50, 700),
            pick('Fasting Blood Sugar > 120 mg/dl', YES_NO),
            pick('Resting Electrocardiographic results', {'Normal': 0, 'ST-T wave abnormality': 1,
                                                          'Left ventricular hypertrophy': 2}),
            num('Maximum Heart Rate achieved', 30, 250),
            pick('Exercise Induced Angina', YES_NO),
            num('ST depression induced by exercise', 0, 10),
            pick('Slope of the peak exercise ST segment', {'Upsloping': 0, 'Flat': 1, 'Downsloping': 2}),
            pick('Major vessels colored by flourosopy', {str(i): i for i in range(5)}),
            pick('Thalassemia (thal)', {'Normal': 0, 'Fixed defect': 1, 'Reversable defect': 2, 'Other': 3}),
        ],
    },
    'Parkinsons Prediction': {
        'title': "Parkinson's Disease Prediction using ML",
        'button': "Parkinson's Test Result",
        'model': 'parkinsons_model.skops',
        'columns': 5,
        'positive': "The person has Parkinson's disease",
        'negative': "The person does not have Parkinson's disease",
        'zero_is_missing': set(),
        'note': ('Low reliability: this model was trained on recordings of only 32 people and, validated on unseen '
                 'people, is right about 7 times in 10 and often mislabels healthy voices. Treat it as a demo.'),
        'fields': [num(name) for name in (
            'MDVP:Fo(Hz)', 'MDVP:Fhi(Hz)', 'MDVP:Flo(Hz)', 'MDVP:Jitter(%)', 'MDVP:Jitter(Abs)', 'MDVP:RAP',
            'MDVP:PPQ', 'Jitter:DDP', 'MDVP:Shimmer', 'MDVP:Shimmer(dB)', 'Shimmer:APQ3', 'Shimmer:APQ5',
            'MDVP:APQ', 'Shimmer:DDA', 'NHR', 'HNR', 'RPDE', 'DFA', 'spread1', 'spread2', 'D2', 'PPE')],
    },
}


# --- helpers --------------------------------------------------------------------------------------------
@st.cache_resource
def load_model(filename):
    return read_model(MODEL_DIR / filename)


def describe(model, values, positive, negative):
    """Predict one row and word the result with the model's probability of the positive class."""
    chance = model.predict_proba([values])[0][1]
    verdict = positive if model.predict([values])[0] == 1 else negative
    return f'{verdict} (estimated probability {chance:.0%})'


def zeros_as_missing(values, indices):
    """A 0 in these measurements means "not measured" in the training data; the model fills it in itself."""
    return [float('nan') if i in indices and v == 0 else v for i, v in enumerate(values)]


def show_input_errors(errors):
    st.error('Please correct these fields:\n\n' + '\n'.join(f'- {e}' for e in errors))


def draw_field(field, key):
    """Draw one input and return what the user entered as text ('' while empty)."""
    if 'options' in field:
        picked = st.selectbox(field['label'], list(field['options']), index=None, placeholder='Select...', key=key)
        return '' if picked is None else str(field['options'][picked])
    return st.text_input(field['label'], key=key)


def render(page_name):
    page = PAGES[page_name]
    st.title(page['title'])
    if page.get('note'):
        st.warning(page['note'])

    columns = st.columns(page['columns'])
    entered = {}
    for i, field in enumerate(page['fields']):
        with columns[i % page['columns']]:
            entered[field['label']] = draw_field(field, f'{page_name}:{field["label"]}')

    result_key = f'{page_name}:result'
    if st.button(page['button']):
        limits = {f['label']: f['limits'] for f in page['fields'] if f.get('limits')}
        values, errors = parse_inputs(entered, limits)
        if errors:
            st.session_state.pop(result_key, None)
            show_input_errors(errors)
        else:
            values = zeros_as_missing(values, page['zero_is_missing'])
            text = describe(load_model(page['model']), values, page['positive'], page['negative'])
            st.session_state[result_key] = (entered, text)

    # keep showing the result only while the inputs are the ones it was computed from
    saved = st.session_state.get(result_key)
    if saved and saved[0] == entered:
        st.success(saved[1])
        st.caption(DISCLAIMER)


# --- app ------------------------------------------------------------------------------------------------
try:
    for page in PAGES.values():
        load_model(page['model'])
except (OSError, ValueError) as e:
    st.error(f'Could not load the saved models from "{MODEL_DIR}": {e}')
    st.stop()

with st.sidebar:
    selected = option_menu('Multiple Disease Prediction System', list(PAGES),
                           icons=['activity', 'heart', 'person'], default_index=0)

render(selected)
