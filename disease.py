# -*- coding: utf-8 -*-
"""
Created on Thurs May 04 14:24:51 2023

@author: Chakshit Gaur
"""

import pickle
from pathlib import Path

import streamlit as st
from streamlit_option_menu import option_menu

from validation import parse_inputs


MODEL_DIR = Path(__file__).resolve().parent / 'saved model'


def show_input_errors(errors):
    st.error('Please correct these fields:\n\n' + '\n'.join(f'- {e}' for e in errors))


@st.cache_resource
def load_model(filename):
    with open(MODEL_DIR / filename, 'rb') as f:
        return pickle.load(f)


# loading the saved models
try:
    diabetes_model = load_model('diabetes_model.sav')
    heart_disease_model = load_model('heart_disease_model.sav')
    parkinsons_model = load_model('parkinsons_model.sav')
except (OSError, pickle.UnpicklingError) as e:
    st.error(f'Could not load the saved models from "{MODEL_DIR}": {e}')
    st.stop()


def describe(model, values, positive, negative):
    """Predict one row and word the result with the model's probability of the positive class."""
    chance = model.predict_proba([values])[0][1]
    verdict = positive if model.predict([values])[0] == 1 else negative
    return f'{verdict} (estimated probability {chance:.0%})'


def zeros_as_missing(values, indices):
    """A 0 in these measurements means "not measured" in the training data; the model fills it in itself."""
    return [float('nan') if i in indices and v == 0 else v for i, v in enumerate(values)]


def choice(label, options, key):
    """A selectbox of readable options that returns the numeric code as text ('' while nothing is picked)."""
    picked = st.selectbox(label, list(options), index=None, placeholder='Select...', key=key)
    return '' if picked is None else str(options[picked])


DISCLAIMER = 'Educational tool only - not a medical diagnosis. Please consult a healthcare professional.'


# sidebar for navigation
with st.sidebar:
    
    selected = option_menu('Multiple Disease Prediction System',
                          
                          ['Diabetes Prediction',
                           'Heart Disease Prediction',
                           'Parkinsons Prediction'],
                          icons=['activity','heart','person'],
                          default_index=0)
    
    
DIABETES_LIMITS = {
    'Number of Pregnancies': (0, 20), 'Glucose Level': (1, 600), 'Blood Pressure value': (1, 300),
    'Skin Thickness value': (0, 100), 'Insulin Level': (0, 1000), 'BMI value': (1, 100),
    'Diabetes Pedigree Function value': (0, 3), 'Age of the Person': (1, 120),
}

HEART_LIMITS = {
    'Age': (1, 120), 'Resting Blood Pressure': (50, 300), 'Serum Cholestoral in mg/dl': (50, 700),
    'Maximum Heart Rate achieved': (30, 250), 'ST depression induced by exercise': (0, 10),
}

SEX = {'Female': 0, 'Male': 1}
CHEST_PAIN = {'Typical angina': 0, 'Atypical angina': 1, 'Non-anginal pain': 2, 'Asymptomatic': 3}
YES_NO = {'No': 0, 'Yes': 1}
RESTECG = {'Normal': 0, 'ST-T wave abnormality': 1, 'Left ventricular hypertrophy': 2}
SLOPE = {'Upsloping': 0, 'Flat': 1, 'Downsloping': 2}
VESSELS = {str(i): i for i in range(5)}
THAL = {'Normal': 0, 'Fixed defect': 1, 'Reversable defect': 2, 'Other': 3}


# Diabetes Prediction Page
if (selected == 'Diabetes Prediction'):
    
    # page title
    st.title('Diabetes Prediction using ML')
    
    
    # getting the input data from the user
    col1, col2, col3 = st.columns(3)
    
    with col1:
        Pregnancies = st.text_input('Number of Pregnancies', key='f1')
        
    with col2:
        Glucose = st.text_input('Glucose Level', key='f2')
    
    with col3:
        BloodPressure = st.text_input('Blood Pressure value', key='f3')
    
    with col1:
        SkinThickness = st.text_input('Skin Thickness value', key='f4')
    
    with col2:
        Insulin = st.text_input('Insulin Level', key='f5')
    
    with col3:
        BMI = st.text_input('BMI value', key='f6')
    
    with col1:
        DiabetesPedigreeFunction = st.text_input('Diabetes Pedigree Function value', key='f7')
    
    with col2:
        Age = st.text_input('Age of the Person', key='f8')
    
    
    # code for Prediction
    diab_diagnosis = ''
    
    # creating a button for Prediction
    
    if st.button('Diabetes Test Result'):
        values, errors = parse_inputs({
            'Number of Pregnancies': Pregnancies, 'Glucose Level': Glucose,
            'Blood Pressure value': BloodPressure, 'Skin Thickness value': SkinThickness,
            'Insulin Level': Insulin, 'BMI value': BMI,
            'Diabetes Pedigree Function value': DiabetesPedigreeFunction, 'Age of the Person': Age,
        }, DIABETES_LIMITS)
        if errors:
            show_input_errors(errors)
        else:
            # Glucose, BloodPressure, SkinThickness, Insulin, BMI: 0 means "not measured"
            values = zeros_as_missing(values, {1, 2, 3, 4, 5})
            diab_diagnosis = describe(diabetes_model, values, 'The person is diabetic', 'The person is not diabetic')

    if diab_diagnosis:
        st.success(diab_diagnosis)
        st.caption(DISCLAIMER)




# Heart Disease Prediction Page
if (selected == 'Heart Disease Prediction'):
    
    # page title
    st.title('Heart Disease Prediction using ML')
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.text_input('Age', key='f9')
        
    with col2:
        sex = choice('Sex', SEX, 'sex')
        
    with col3:
        cp = choice('Chest Pain types', CHEST_PAIN, 'cp')
        
    with col1:
        trestbps = st.text_input('Resting Blood Pressure', key='f12')
        
    with col2:
        chol = st.text_input('Serum Cholestoral in mg/dl', key='f13')
        
    with col3:
        fbs = choice('Fasting Blood Sugar > 120 mg/dl', YES_NO, 'fbs')
        
    with col1:
        restecg = choice('Resting Electrocardiographic results', RESTECG, 'restecg')
        
    with col2:
        thalach = st.text_input('Maximum Heart Rate achieved', key='f16')
        
    with col3:
        exang = choice('Exercise Induced Angina', YES_NO, 'exang')
        
    with col1:
        oldpeak = st.text_input('ST depression induced by exercise', key='f18')
        
    with col2:
        slope = choice('Slope of the peak exercise ST segment', SLOPE, 'slope')
        
    with col3:
        ca = choice('Major vessels colored by flourosopy', VESSELS, 'ca')
        
    with col1:
        thal = choice('Thalassemia (thal)', THAL, 'thal')
        
        
     
      
    # code for Prediction
    heart_diagnosis = ''
    
    # creating a button for Prediction
    
    if st.button('Heart Disease Test Result'):
        values, errors = parse_inputs({
            'Age': age, 'Sex': sex, 'Chest Pain types': cp, 'Resting Blood Pressure': trestbps,
            'Serum Cholestoral in mg/dl': chol, 'Fasting Blood Sugar > 120 mg/dl': fbs,
            'Resting Electrocardiographic results': restecg, 'Maximum Heart Rate achieved': thalach,
            'Exercise Induced Angina': exang, 'ST depression induced by exercise': oldpeak,
            'Slope of the peak exercise ST segment': slope, 'Major vessels colored by flourosopy': ca,
            'thal': thal,
        }, HEART_LIMITS)
        if errors:
            show_input_errors(errors)
        else:
            heart_diagnosis = describe(heart_disease_model, values, 'The person is having heart disease',
                                       'The person does not have any heart disease')

    if heart_diagnosis:
        st.success(heart_diagnosis)
        st.caption(DISCLAIMER)
        
    
    

# Parkinson's Prediction Page
if (selected == "Parkinsons Prediction"):
    
    # page title
    st.title("Parkinson's Disease Prediction using ML")
    
    col1, col2, col3, col4, col5 = st.columns(5)  
    
    with col1:
        fo = st.text_input('MDVP:Fo(Hz)', key='f22')
        
    with col2:
        fhi = st.text_input('MDVP:Fhi(Hz)', key='f23')
        
    with col3:
        flo = st.text_input('MDVP:Flo(Hz)', key='f24')
        
    with col4:
        Jitter_percent = st.text_input('MDVP:Jitter(%)', key='f25')
        
    with col5:
        Jitter_Abs = st.text_input('MDVP:Jitter(Abs)', key='f26')
        
    with col1:
        RAP = st.text_input('MDVP:RAP', key='f27')
        
    with col2:
        PPQ = st.text_input('MDVP:PPQ', key='f28')
        
    with col3:
        DDP = st.text_input('Jitter:DDP', key='f29')
        
    with col4:
        Shimmer = st.text_input('MDVP:Shimmer', key='f30')
        
    with col5:
        Shimmer_dB = st.text_input('MDVP:Shimmer(dB)', key='f31')
        
    with col1:
        APQ3 = st.text_input('Shimmer:APQ3', key='f32')
        
    with col2:
        APQ5 = st.text_input('Shimmer:APQ5', key='f33')
        
    with col3:
        APQ = st.text_input('MDVP:APQ', key='f34')
        
    with col4:
        DDA = st.text_input('Shimmer:DDA', key='f35')
        
    with col5:
        NHR = st.text_input('NHR', key='f36')
        
    with col1:
        HNR = st.text_input('HNR', key='f37')
        
    with col2:
        RPDE = st.text_input('RPDE', key='f38')
        
    with col3:
        DFA = st.text_input('DFA', key='f39')
        
    with col4:
        spread1 = st.text_input('spread1', key='f40')
        
    with col5:
        spread2 = st.text_input('spread2', key='f41')
        
    with col1:
        D2 = st.text_input('D2', key='f42')
        
    with col2:
        PPE = st.text_input('PPE', key='f43')
        
    
    
    # code for Prediction
    parkinsons_diagnosis = ''
    
    # creating a button for Prediction    
    if st.button("Parkinson's Test Result"):
        values, errors = parse_inputs({
            'MDVP:Fo(Hz)': fo, 'MDVP:Fhi(Hz)': fhi, 'MDVP:Flo(Hz)': flo,
            'MDVP:Jitter(%)': Jitter_percent, 'MDVP:Jitter(Abs)': Jitter_Abs, 'MDVP:RAP': RAP,
            'MDVP:PPQ': PPQ, 'Jitter:DDP': DDP, 'MDVP:Shimmer': Shimmer, 'MDVP:Shimmer(dB)': Shimmer_dB,
            'Shimmer:APQ3': APQ3, 'Shimmer:APQ5': APQ5, 'MDVP:APQ': APQ, 'Shimmer:DDA': DDA,
            'NHR': NHR, 'HNR': HNR, 'RPDE': RPDE, 'DFA': DFA, 'spread1': spread1, 'spread2': spread2,
            'D2': D2, 'PPE': PPE,
        })
        if errors:
            show_input_errors(errors)
        else:
            # the saved model is a scaler + SVC pipeline, so raw measurements go straight in
            parkinsons_diagnosis = describe(parkinsons_model, values, "The person has Parkinson's disease",
                                            "The person does not have Parkinson's disease")

    if parkinsons_diagnosis:
        st.success(parkinsons_diagnosis)
        st.caption(DISCLAIMER)


