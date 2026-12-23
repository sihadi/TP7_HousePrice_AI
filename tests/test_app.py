"""TP9 : tests du code avec un faux LLM. Ollama n'est jamais appelé."""
import json

import joblib
import pytest
import requests
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import api, main, nlp, schemas

REPONSE = {
    "area_m2": 90, "bedrooms": 3, "bathrooms": 2,
    "age_years": 5, "distance_center_km": 4, "neighborhood": "Maarif",
}
client = TestClient(api.app)
modele_requis = pytest.mark.skipif(
    not main.MODEL_PATH.exists(), reason="models/model.joblib absent (géré par DVC)")


@pytest.fixture
def faux_llm(monkeypatch):
    """Remplace le LLM par une réponse préparée, modifiable champ par champ."""
    def installer(**changements):
        texte = json.dumps({**REPONSE, **changements})
        monkeypatch.setattr(nlp, "extract_raw_features", lambda message: texte)
    return installer


def test_extraction_valide(faux_llm):
    faux_llm()
    assert nlp.extract_features("peu importe").model_dump() == REPONSE


@pytest.mark.parametrize("champ, valeur", [
    ("distance_center_km", -4), ("area_m2", -90), ("area_m2", 0),
    ("bedrooms", -1), ("bedrooms", 21), ("age_years", 201), ("area_m2", "grande"),
])
def test_valeur_impossible_refusee(faux_llm, champ, valeur):
    faux_llm(**{champ: valeur})
    with pytest.raises(ValidationError) as erreur:
        nlp.extract_features("peu importe")
    assert erreur.value.errors()[0]["loc"] == (champ,)


def test_champ_inconnu_refuse(faux_llm):
    faux_llm(piscine=True)
    with pytest.raises(ValidationError):
        nlp.extract_features("peu importe")


def test_json_invalide_refuse(monkeypatch):
    monkeypatch.setattr(nlp, "extract_raw_features", lambda message: "Voici le logement")
    with pytest.raises(ValidationError):
        nlp.extract_features("peu importe")


def test_quartier_inconnu_refuse(faux_llm):
    """Casablanca est une chaîne valide, mais pas un quartier connu du modèle."""
    faux_llm(neighborhood="Casablanca")
    with pytest.raises(ValidationError):
        nlp.extract_features("peu importe")


@modele_requis
def test_quartiers_identiques_a_ceux_du_modele():
    """Les quartiers autorisés sont exactement les catégories vues à l'entraînement."""
    encodeur = (joblib.load(main.MODEL_PATH).named_steps["preprocessor"]
                .named_transformers_["cat"].named_steps["onehot"])
    assert set(schemas.QUARTIERS) == set(encodeur.categories_[0])


def test_information_manquante_sans_prediction(faux_llm, monkeypatch):
    faux_llm(bathrooms=None)

    def interdit(features):
        raise AssertionError("le modèle ML ne doit pas être appelé")

    monkeypatch.setattr(api, "predire_prix", interdit)
    reponse = client.post("/estimate", json={"description": "x"})
    assert reponse.status_code == 422
    assert reponse.json()["detail"]["champs"] == ["bathrooms"]


def test_health():
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json()["status"] == "ok"


@modele_requis
def test_estimation_complete(faux_llm):
    faux_llm()
    reponse = client.post("/estimate", json={"description": "x"})
    assert reponse.status_code == 200
    assert reponse.json()["price_mad"] > 0


def test_ollama_arrete(monkeypatch):
    def panne(message):
        raise requests.exceptions.ConnectionError

    monkeypatch.setattr(nlp, "extract_raw_features", panne)
    assert client.post("/estimate", json={"description": "x"}).status_code == 503
