from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load model and encoders
model = pickle.load(open("employee_attrition_model.pkl", "rb"))
encoders = pickle.load(open("encoders.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    data = {}

    categorical_columns = [
        "BusinessTravel",
        "Department",
        "EducationField",
        "Gender",
        "JobRole",
        "MaritalStatus",
        "OverTime"
    ]

    for col in categorical_columns:
        value = request.form[col]
        data[col] = encoders[col].transform([value])[0]

    numeric_columns = [
        "Age",
        "DailyRate",
        "DistanceFromHome",
        "Education",
        "EnvironmentSatisfaction",
        "HourlyRate",
        "JobInvolvement",
        "JobLevel",
        "JobSatisfaction",
        "MonthlyIncome",
        "MonthlyRate",
        "NumCompaniesWorked",
        "PercentSalaryHike",
        "PerformanceRating",
        "RelationshipSatisfaction",
        "StockOptionLevel",
        "TotalWorkingYears",
        "TrainingTimesLastYear",
        "WorkLifeBalance",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsSinceLastPromotion",
        "YearsWithCurrManager"
    ]

    for col in numeric_columns:
        data[col] = float(request.form[col])

    feature_order = [
        'Age','BusinessTravel','DailyRate','Department',
        'DistanceFromHome','Education','EducationField',
        'EnvironmentSatisfaction','Gender','HourlyRate',
        'JobInvolvement','JobLevel','JobRole',
        'JobSatisfaction','MaritalStatus','MonthlyIncome',
        'MonthlyRate','NumCompaniesWorked','OverTime',
        'PercentSalaryHike','PerformanceRating',
        'RelationshipSatisfaction','StockOptionLevel',
        'TotalWorkingYears','TrainingTimesLastYear',
        'WorkLifeBalance','YearsAtCompany',
        'YearsInCurrentRole','YearsSinceLastPromotion',
        'YearsWithCurrManager'
    ]

    df = pd.DataFrame([[data[col] for col in feature_order]], columns=feature_order)

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0]

    if prediction == 1:
        result = "Employee is Likely to Leave"
        confidence = round(max(probability) * 100, 2)
        color = "red"
    else:
        result = "Employee is Likely to Stay"
        confidence = round(max(probability) * 100, 2)
        color = "green"

    return render_template(
        "result.html",
        result=result,
        confidence=confidence,
        color=color
    )


if __name__ == "__main__":
    app.run(debug=True)