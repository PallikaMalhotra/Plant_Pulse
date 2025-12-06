from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load both models
rf_model = pickle.load(open(r"C:\Users\GARIMA BATTA\Downloads\Ml_project_final\medical_insurance_rf_top6_model.pkl", "rb"))
gb_model = pickle.load(open(r"C:\Users\GARIMA BATTA\Downloads\Ml_project_final\medical_insurance_gb_top6_model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("home.html")

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template("predict.html")

    # Read form data
    smoker = int(request.form['smoker'])
    age = float(request.form['age'])
    bmi = float(request.form['bmi'])       # Height-weight se calculate hua value
    children = float(request.form['children'])
    coverage_level = int(request.form['coverage_level'])

    # Prepare input in model order
    features = np.array([[smoker, age, bmi, children, coverage_level]])

    # Predictions
    rf_pred = rf_model.predict(features)[0]
    gb_pred = gb_model.predict(features)[0]

    return render_template(
        "predict.html",
        rf_prediction=f"{rf_pred:.2f}",
        gb_prediction=f"{gb_pred:.2f}"
    )

if __name__ == '__main__':
    app.run(debug=True)
