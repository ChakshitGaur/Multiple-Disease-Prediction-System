<p align="center"><img src="docs/logo.svg" width="110" alt="Multiple Disease Prediction logo"></p>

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
- skops (safe model files)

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
│   ├── diabetes_model.skops
│   ├── heart_disease_model.skops
│   └── parkinsons_model.skops
│
├── tests/
├── .github/workflows/tests.yml
├── modelio.py          # safe model save/load (skops, not pickle)
├── disease.py          # Streamlit app (pages are described by data)
├── validation.py
├── train_models.py
├── train_parkinsons.py
├── requirements.txt
├── Dockerfile
├── ruff.toml
├── .streamlit/config.toml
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

## 🐳 Docker

```bash
docker build -t disease-prediction .
docker run -p 8501:8501 disease-prediction
```

## 🧪 Tests

```bash
python -m pytest -q
```

The same tests run on every push via GitHub Actions (`.github/workflows/tests.yml`). The tests check the form parsing, that each saved model still predicts sensibly on its dataset, and that empty, non-numeric (`nan`, `inf`) and out-of-range input shows a message instead of crashing.

## 🔁 Retraining the models

```bash
python train_models.py        # diabetes + heart disease
python train_parkinsons.py    # Parkinson's
```

All three models are scikit-learn pipelines ending in logistic regression, so the app shows an estimated probability with each result.

- **Diabetes:** a `0` in Glucose, Blood Pressure, Skin Thickness, Insulin or BMI means "not measured" in the dataset (374 of 768 Insulin values). Those zeros are treated as missing and filled with the median, in training and in the app. Classes are weighted so more diabetic people are caught (cross-validated recall about 0.70).
- **Heart disease:** about 79% accuracy on a held-out 20%, cross-validated recall about 0.88.
- **Parkinson's:** the data has 195 recordings of only 32 people, so evaluation is a 5-fold cross-validation grouped by person (about 71% accuracy; healthy people are recognised only about half the time). The earlier ~90% figure came from a random split that leaked the same person into train and test.

Models are stored in the [skops](https://skops.readthedocs.io) format rather than pickle, because unpickling a tampered file can run arbitrary code; the loader also rejects any type outside a small allowlist.

Run these again after upgrading scikit-learn: a model saved by another version makes scikit-learn warn that its results "might be invalid", and the tests fail if that warning appears.
