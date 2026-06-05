from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load models
diabetes_model = pickle.load(open("diabetes_model.pkl", "rb"))
heart_model = pickle.load(open("heart_model.pkl", "rb"))

# Load scalers
diabetes_scaler = pickle.load(open("diabetes_scaler.pkl", "rb"))
heart_scaler = pickle.load(open("heart_scaler.pkl", "rb"))


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():

    data = [float(x) for x in request.form.values()]

    final_input = np.array(data).reshape(1, -1)

    final_input = diabetes_scaler.transform(final_input)

    prediction = diabetes_model.predict(final_input)

    result = "Diabetic" if prediction[0] == 1 else "Not Diabetic"

    return render_template("index.html", diabetes_result=result)


@app.route('/predict_heart', methods=['POST'])
def predict_heart():

    data = [float(x) for x in request.form.values()]

    final_input = np.array(data).reshape(1, -1)

    final_input = heart_scaler.transform(final_input)

    prediction = heart_model.predict(final_input)

    result = "Heart Disease Detected" if prediction[0] == 1 else "No Heart Disease"

    return render_template("index.html", heart_result=result)


if __name__ == "__main__":
    app.run(debug=True)