"""Étape 4 : description libre -> LLM -> Pydantic -> modèle ML -> prix en MAD."""
from pathlib import Path

import joblib
import pandas as pd
import requests
from pydantic import ValidationError

from app.nlp import OLLAMA_URL, extract_features
from app.schemas import HouseFeatures

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "model.joblib"

REQUIRED_FIELDS = [
    "area_m2", "bedrooms", "bathrooms",
    "age_years", "distance_center_km", "neighborhood",
]


def champs_manquants(features: HouseFeatures) -> list[str]:
    """Champs nécessaires au modèle mais absents de la description."""
    return [nom for nom in REQUIRED_FIELDS if getattr(features, nom) is None]


def predire_prix(features: HouseFeatures) -> float:
    """Prix en MAD, calculé par le pipeline entraîné à l'atelier 7."""
    model = joblib.load(MODEL_PATH)
    X = pd.DataFrame([features.model_dump()], columns=REQUIRED_FIELDS)
    return float(model.predict(X)[0])


def main():
    message = input("Décrivez le logement : ")
    try:
        features = extract_features(message)
        print("\nCaractéristiques extraites et validées :")
        print(features.model_dump())

        missing = champs_manquants(features)
        if missing:
            print("\nInformations manquantes :", ", ".join(missing))
            print("Complétez la description avant la prédiction.")
            return

        print(f"\nPrix estimé : {predire_prix(features):,.2f} MAD")
    except requests.exceptions.ConnectionError:
        print(f"\nImpossible de joindre Ollama sur {OLLAMA_URL}.")
        print("Démarrez Ollama (ollama serve), puis réessayez.")
    except ValidationError as error:
        print("\nDonnées rejetées par Pydantic :")
        print(error)
    except OSError as error:  # autre erreur HTTP, ou fichier du modèle absent
        print("\nImpossible de traiter la demande :", error)


if __name__ == "__main__":
    main()
