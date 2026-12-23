"""Étape 3 : schéma Pydantic des caractéristiques d'un logement.

Les noms des champs sont ceux des colonnes utilisées dans src/train.py.
"""
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

# Quartiers vus à l'entraînement (vérifiés par un test sur model.joblib).
Quartier = Literal["Ain Sebaa", "Centre", "Maarif", "Sidi Maarouf"]
QUARTIERS = get_args(Quartier)


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    area_m2: float | None = Field(default=None, gt=0)
    bedrooms: int | None = Field(default=None, ge=0, le=20)
    bathrooms: int | None = Field(default=None, ge=0, le=20)
    age_years: float | None = Field(default=None, ge=0, le=200)
    distance_center_km: float | None = Field(default=None, ge=0)
    neighborhood: Quartier | None = None
