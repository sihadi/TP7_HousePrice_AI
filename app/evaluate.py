"""TP9, étape 2 : mesure la qualité du vrai LLM sur des phrases de référence.

valid_rate     : part des réponses acceptées par Pydantic.
field_accuracy : part des champs du JSON brut égaux à la valeur attendue
                 (un champ absent de la phrase doit valoir null).
avg_seconds    : temps moyen d'extraction, hors chargement initial du LLM.
"""
import json
import time
from pathlib import Path

from pydantic import ValidationError

from app.nlp import extract_raw_features
from app.schemas import HouseFeatures

RACINE = Path(__file__).resolve().parents[1]
JEU = RACINE / "tests" / "jeu_evaluation.json"
SORTIE = RACINE / "TP_9" / "resultats" / "evaluation.json"


def egal(obtenu, attendu) -> bool:
    if isinstance(attendu, (int, float)):
        try:
            return float(obtenu) == float(attendu)
        except (TypeError, ValueError):
            return False
    return obtenu == attendu


def main():
    cas = json.loads(JEU.read_text(encoding="utf-8"))
    extract_raw_features("Bonjour")  # chargement du LLM, non mesuré
    lignes, valides, corrects, total = [], 0, 0, 0
    for c in cas:
        debut = time.perf_counter()
        raw = extract_raw_features(c["phrase"])
        duree = time.perf_counter() - debut
        try:
            HouseFeatures.model_validate_json(raw)
            valide = True
        except ValidationError:
            valide = False
        try:
            obtenu = json.loads(raw)
        except json.JSONDecodeError:
            obtenu = {}
        erreurs = {k: {"attendu": v, "obtenu": obtenu.get(k, "<absent>")}
                   for k, v in c["attendu"].items() if not egal(obtenu.get(k, "<absent>"), v)}
        n = len(c["attendu"])
        valides += valide
        corrects += n - len(erreurs)
        total += n
        lignes.append({"phrase": c["phrase"], "json_brut": raw, "valide": valide,
                       "score": f"{n - len(erreurs)}/{n}", "erreurs": erreurs,
                       "secondes": round(duree, 2)})
        print(f"{n - len(erreurs)}/{n} valide={valide} {duree:5.2f}s  {c['phrase'][:60]}")
        for k, e in erreurs.items():
            print(f"      {k}: attendu {e['attendu']!r}, obtenu {e['obtenu']!r}")
    bilan = {"valid_rate": round(valides / len(cas), 3),
             "field_accuracy": round(corrects / total, 3),
             "avg_seconds": round(sum(x["secondes"] for x in lignes) / len(cas), 2)}
    print(json.dumps(bilan, indent=2))
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(json.dumps({"bilan": bilan, "details": lignes},
                                 ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
