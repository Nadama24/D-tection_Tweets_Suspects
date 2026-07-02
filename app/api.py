"""
API FastAPI pour la détection de tweets suspects (Partie 7 - Option B).

Usage :
    uvicorn app.api:app --reload --port 8000

Endpoints :
    GET  /health
    POST /predict   body: {"text": "..."}
"""
import sys
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocess import clean_text

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

app = FastAPI(
    title="API de Détection de Tweets Suspects",
    description="Examen final - Git & DVC",
    version="1.0.0",
)

vectorizer = joblib.load(MODELS_DIR / "vectorizer.joblib")
model = joblib.load(MODELS_DIR / "best_model.joblib")
with open(MODELS_DIR / "best_model_name.txt") as f:
    MODEL_NAME = f.read().strip()


class TweetRequest(BaseModel):
    text: str


class PredictionResponse(BaseModel):
    text: str
    label: int
    label_name: str
    probability_suspect: float
    model: str


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: TweetRequest):
    cleaned = clean_text(request.text)
    X = vectorizer.transform([cleaned])

    pred = int(model.predict(X)[0])
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X)[0, 1])
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X)[0]
        proba = float(1 / (1 + pow(2.718281828, -score)))
    else:
        proba = float(pred)

    return PredictionResponse(
        text=request.text,
        label=pred,
        label_name="suspect" if pred == 1 else "normal",
        probability_suspect=proba,
        model=MODEL_NAME,
    )
