from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI()
model = joblib.load("models/production_model.pkl")

@app.post("/predict")
def predict(features: list):
    prediction = model.predict([features])
    return {"churn_prediction": int(prediction[0])}
