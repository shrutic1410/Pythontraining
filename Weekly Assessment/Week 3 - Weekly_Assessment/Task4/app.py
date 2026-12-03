
# app.py

from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from transformers import pipeline
import torch

app = FastAPI(
    title="DistilBERT Sentiment Analysis API",
    description="Sentiment prediction using fine-tuned DistilBERT",
    version="1.0"
)


# Load model only once when application starts
device = 0 if torch.cuda.is_available() else -1

classifier = pipeline(
    "text-classification",
    model="./saved_model",
    tokenizer="./saved_model",
    device=device
)


# Request schema
class PredictionRequest(BaseModel):

    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        if not value.strip():
            raise ValueError("Text cannot be empty")
        return value


# Prediction endpoint
@app.post("/predict")
def predict(request: PredictionRequest):

    result = classifier(request.text)[0]

    return {
        "text": request.text,
        "label": result["label"],
        "confidence": round(
            float(result["score"]), 4
        )
    }


@app.get("/")
def home():
    return {
        "message": "DistilBERT Sentiment API is running"
    }
