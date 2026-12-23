"""TP9, étape 4 : API FastAPI de HousePrice_AI."""
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError

from app import nlp
from app.main import MODEL_PATH, champs_manquants, predire_prix

app = FastAPI(title="HousePrice_AI", version="1.0")


class Demande(BaseModel):
    description: str = Field(min_length=1)


@app.get("/health")
def health():
    """Le service répond ; indique aussi si le modèle ML est présent."""
    return {"status": "ok", "model_present": MODEL_PATH.exists()}


@app.post("/estimate")
def estimate(demande: Demande):
    try:
        features = nlp.extract_features(demande.description)
    except ValidationError as error:
        details = [{"champ": ".".join(map(str, e["loc"])), "message": e["msg"]}
                   for e in error.errors()]
        raise HTTPException(422, {"erreur": "Données refusées", "details": details}) from error
    except requests.RequestException as error:
        raise HTTPException(503, "Le LLM (Ollama) est injoignable.") from error

    manquants = champs_manquants(features)
    if manquants:
        raise HTTPException(422, {"erreur": "Informations manquantes", "champs": manquants})
    return {"features": features.model_dump(), "price_mad": round(predire_prix(features), 2)}
