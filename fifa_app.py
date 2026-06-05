from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib as b

app = FastAPI(title="FIFA player market value prediction")
model = b.load('fifa_data.pkl')

class PlayerFeatures(BaseModel):
    BOV: int
    OVA: int
    POT: int
    Reactions: int
    Base_Stats: int
    Short_Passing: int
    Dribbling: int
    Composure: int
    Total_Stats: int

@app.post("/predict")
def predict_value(player: PlayerFeatures):
    features = np.array([[player.BOV, player.OVA, player.POT, player.Reactions, player.Base_Stats, player.Short_Passing, player.Dribbling, player.Composure, player.Total_Stats]])
    prediction = model.predict(features)
    return {
        "BOV": player.BOV,
        "OVA": player.OVA,
        "POT": player.POT,
        "Reactions": player.Reactions,
        "Base_Stats": player.Base_Stats,
        "Short_Passing": player.Short_Passing,
        "Dribbling": player.Dribbling,
        "Composure": player.Composure,
        "Total_Stats": player.Total_Stats,
        "predicted_value": round(prediction[0], 2)
    }






