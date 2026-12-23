"""Étape 5 : exécute les exercices 1 à 4 et enregistre les résultats bruts.

Les appels sont séquentiels pour que les temps de réponse soient comparables.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from pydantic import ValidationError

from app.main import MODEL_PATH, REQUIRED_FIELDS
from app.nlp import extract_raw_features
from app.schemas import HouseFeatures

SORTIE = Path(__file__).resolve().parents[1] / "TP_8" / "resultats"

A = "Maison à Maarif, 120 m², 3 chambres, 2 salles de bain, 10 ans, à 5,5 km du centre."
B = ("Je souhaite acheter à Maarif une maison de 120 mètres carrés, comprenant trois "
     "chambres et deux salles de bain. Elle a dix ans et se situe à cinq kilomètres "
     "et demi du centre.")
REFERENCE = {"area_m2": 120, "bedrooms": 3, "bathrooms": 2, "age_years": 10,
             "distance_center_km": 5.5, "neighborhood": "Maarif"}

MESSAGES = {
    "ex1_A": A,
    "ex1_B": B,
    "ex2_appartement": "Je cherche un appartement de 90 m² avec deux chambres à Casablanca.",
    "ex2_vague": "Je cherche une grande maison familiale dans un quartier calme.",
    "ex3_surface": "Maison à Maarif de -120 m², 3 chambres, 2 salles de bain, 10 ans, à 5,5 km du centre.",
    "ex3_chambres": "Maison à Maarif de 120 m², -3 chambres, 2 salles de bain, 10 ans, à 5,5 km du centre.",
    "ex3_distance": "Maison à Maarif de 120 m², 3 chambres, 2 salles de bain, 10 ans, à -5,5 km du centre.",
}


def essai(model, nom, message, temperature=0):
    debut = time.perf_counter()
    raw = extract_raw_features(message, temperature)
    r = {"essai": nom, "message": message, "temperature": temperature,
         "temps_s": round(time.perf_counter() - debut, 2), "json_brut": raw}
    try:
        values = HouseFeatures.model_validate_json(raw).model_dump()
        r["valide"] = values
        r["manquants"] = [c for c in REQUIRED_FIELDS if values[c] is None]
        r["conforme_reference"] = values == REFERENCE
        if not r["manquants"]:
            X = pd.DataFrame([values], columns=REQUIRED_FIELDS)
            r["prix_mad"] = round(float(model.predict(X)[0]), 2)
    except ValidationError as error:
        r["erreurs_pydantic"] = [
            f"{'.'.join(map(str, e['loc']))}: {e['msg']} (reçu : {e['input']!r})"
            for e in error.errors()]
    print(json.dumps(r, ensure_ascii=False, indent=1), flush=True)
    return r


def lancer(groupe):
    model = joblib.load(MODEL_PATH)
    essai(model, "chauffe (chargement du LLM, non retenu)", A)
    if groupe == "ex4":
        essais = [(f"ex4_T{t}_{i}", A, t) for t in (0, 1) for i in range(1, 6)]
    else:
        essais = [(nom, msg, 0) for nom, msg in MESSAGES.items()]
    resultats = [essai(model, *e) for e in essais]
    SORTIE.mkdir(parents=True, exist_ok=True)
    fichier = SORTIE / f"experiences_{groupe}.json"
    fichier.write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Résultats enregistrés dans", fichier)


if __name__ == "__main__":
    # python -m app.experiences ex1-3   ou   python -m app.experiences ex4
    lancer(sys.argv[1] if len(sys.argv) > 1 else "ex1-3")
