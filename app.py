from fastapi import FastAPI
import joblib
import pandas as pd

# Load the model
model = joblib.load("salah_model.pkl")

app = FastAPI()

@app.get("/")
def read_root():
    return {"message": "ML Model API is running"}

@app.post("/predict/")
def predict(shots: int,xG: float):
    data = pd.DataFrame([[shots,xG]], columns=["shots","xG"])
    prediction = model.predict(data)[0]
    return {"Predicted Goals": prediction}