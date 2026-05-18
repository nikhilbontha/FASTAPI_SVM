from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

# =========================
# LOAD MODEL & SCALER
# =========================

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# =========================
# CREATE FASTAPI APP
# =========================

app = FastAPI()

# =========================
# INPUT SCHEMA
# =========================

class StudentData(BaseModel):
    hours_studied: float
    attendance: float

# =========================
# HOME ROUTE
# =========================

@app.get("/")
def home():
    return {
        "message": "SVM Student Pass Prediction API Running"
    }

# =========================
# PREDICTION ROUTE
# =========================

@app.post("/predict")
def predict(data: StudentData):

    # Convert input to array
    input_data = np.array([
        [data.hours_studied, data.attendance]
    ])

    # Scale input
    scaled_data = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(scaled_data)

    result = "Pass" if prediction[0] == 1 else "Fail"

    return {
        "prediction": result,
        "hours_studied": data.hours_studied,
        "attendance": data.attendance
    }