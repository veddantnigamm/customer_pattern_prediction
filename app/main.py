from fastapi import FastAPI
from pydantic import BaseModel

import pandas as pd
import joblib

# =========================
# LOAD ARTIFACTS
# =========================

kmeans = joblib.load("models/kmeans.pkl")
scaler = joblib.load("models/scaler.pkl")

# =========================
# CREATE FASTAPI APP
# =========================

app = FastAPI()

# =========================
# INPUT SCHEMA
# =========================

class CustomerData(BaseModel):
    MonetaryValue: float
    Frequency: int
    Recency: int

# =========================
# PREDICTION ROUTE
# =========================

@app.post("/predict")
def predict(data: CustomerData):

    new_customer = pd.DataFrame({
        "MonetaryValue": [data.MonetaryValue],
        "Frequency": [data.Frequency],
        "Recency": [data.Recency]
    })

    scaled_data = scaler.transform(new_customer)

    cluster = kmeans.predict(scaled_data)

    return {
        "cluster": int(cluster[0])
    }