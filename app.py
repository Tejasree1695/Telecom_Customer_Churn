
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# Load trained model
model_data = joblib.load("churn_model.pkl")

model = model_data["model"]
columns = model_data["columns"]

app = FastAPI(title="Telecom Customer Churn Prediction API")


class CustomerData(BaseModel):
    tenure_months: int
    monthly_charges: float
    support_calls: int
    contract: str
    internet: str
    payment: str


@app.get("/")
def home():
    return {"message": "Telecom Churn Prediction API is running"}


@app.post("/predict")
def predict_churn(customer: CustomerData):

    data = pd.DataFrame([customer.model_dump()])

    # Encode categorical columns
    data = pd.get_dummies(data)

    # Match training columns
    data = data.reindex(columns=columns, fill_value=0)

    prediction = model.predict(data)[0]

    result = "Yes" if prediction == 1 else "No"

    return {
        "churn_prediction": result
    }
