from flask import Flask, render_template, request
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load both models and scalers
rf_d = joblib.load('disease_prediction_model.pkl')
scaler_d = joblib.load('scaler_disease_prediction_model.pkl')

rf_h = joblib.load('disease_prediction_model.pkl')
scaler_h = joblib.load('scaler_disease_prediction_model.pkl')


# Define input column names
cols_d = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DPF', 'Age']
cols_h = ['Age', 'Sex', 'Cp', 'Trestbps', 'Chol', 'Fbs', 'Restecg', 'Thalach', 'Exang', 'Oldpeak', 'Slope', 'Ca', 'Thal']

@app.route('/')
def home():
    return render_template('predictionDisease.html')

@app.route('/predict', methods=['POST'])
def predict():
    disease = request.form['disease']

    if disease == "diabetes":
        values = [float(request.form[c]) for c in cols_d]
        features = pd.DataFrame([values], columns=cols_d)
        features_scaled = scaler_d.transform(features)
        pred = rf_d.predict(features_scaled)[0]
        prob = rf_d.predict_proba(features_scaled)[0][1]
        result = f"Diabetes Prediction: {'⚠️ Disease Detected' if pred==1 else '✅ No Disease'} (Probability: {prob:.2%})"

    elif disease == "heart":
        form = request.form
        Sex = 1 if form['Sex'] == 'male' else 0
        Fbs = 1 if form['Fbs'] == 'yes' else 0
        Exang = 1 if form['Exang'] == 'yes' else 0
        values = [
            float(form['Age']), Sex, float(form['Cp']), float(form['Trestbps']),
            float(form['Chol']), Fbs, float(form['Restecg']), float(form['Thalach']),
            Exang, float(form['Oldpeak']), float(form['Slope']), float(form['Ca']), float(form['Thal'])
        ]
        features = pd.DataFrame([values], columns=cols_h)
        features_scaled = scaler_h.transform(features)
        pred = rf_h.predict(features_scaled)[0]
        prob = rf_h.predict_proba(features_scaled)[0][1]
        result = f"Heart Disease Prediction: {'⚠️ Disease Detected' if pred==1 else '✅ No Disease'} (Probability: {prob:.2%})"

    else:
        result = "Invalid choice."

    return render_template('index.html', prediction_text=result)

if __name__ == '__main__':
    app.run(debug=True)
