# Multiple Disease Prediction System

## 📌 Description

Multiple Disease Prediction System is a machine learning-based web application developed using Python and Streamlit. The application allows users to enter relevant medical parameters and obtain predictions for three different diseases: Diabetes, Heart Disease, and Parkinson's Disease. Separate machine learning models are used for each disease, and the trained models are integrated into the Streamlit application to provide quick and easy predictions through an interactive user interface. The project demonstrates how machine learning can be applied to healthcare-related datasets and how trained models can be deployed as a web application.

## 🩺 Diseases Predicted

- Diabetes
- Heart Disease
- Parkinson's Disease

## 🛠️ Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- NumPy
- Pickle

## 📂 Project Structure

```text
Multiple-Disease-Prediction-System/
│
├── dataset/
│   ├── diabetes.csv
│   ├── heart.csv
│   └── parkinsons.csv
│
├── saved model/
│   ├── diabetes_model.sav
│   ├── heart_disease_model.sav
│   └── parkinsons_model.sav
│
├── tests/
├── .github/workflows/tests.yml
├── disease.py
├── validation.py
├── train_models.py
├── train_parkinsons.py
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚠️ Disclaimer

This project is developed for educational purposes only. The predictions provided by this application should not be considered medical advice or a professional medical diagnosis. Please consult a qualified healthcare professional for medical advice, diagnosis, or treatment.

## ⚙️ Installation

```bash
git clone https://github.com/ChakshitGaur/Multiple-Disease-Prediction-System.git
cd Multiple-Disease-Prediction-System
pip install -r requirements.txt
```

## ▶️ How to Run

```bash
streamlit run disease.py
```

The application will open in your web browser. You can select a disease prediction module and enter the required medical information to receive a prediction.

## 🧪 Tests

```bash
python -m pytest -q
```

The same tests run on every push via GitHub Actions (`.github/workflows/tests.yml`). The tests check the form parsing, that each saved model still predicts sensibly on its dataset, and that empty, non-numeric (`nan`, `inf`) and out-of-range input shows a message instead of crashing.

🔁 Retraining the Parkinson's model
python train_parkinsons.py
This trains a StandardScaler + linear SVC pipeline on dataset/parkinsons.csv (80/20 stratified split, about 90% accuracy on the held-out 20%) and saves it to saved model/parkinsons_model.sav. The scaler is stored inside the model, so the app passes raw measurements straight in.

🔁 Retraining the diabetes and heart models
python train_models.py
This retrains both with the installed scikit-learn (a linear SVC for diabetes, logistic regression for heart disease; 80/20 stratified split, about 77% and 80% accuracy on the held-out 20%) and saves them to saved model/. Run it again after upgrading scikit-learn: a model pickled by another version makes scikit-learn warn that its results "might be invalid", and the tests fail if that warning appears.

📌 Features
- Simple and user-friendly interface
- Prediction for multiple diseases
- Separate machine learning models for each disease
- Pre-trained models included in the project
- Interactive web application using Streamlit
- Easy to run locally and deploy online

## 👨‍💻 Author
**Chakshit Gaur**