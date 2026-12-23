# Compte rendu – Atelier 8 : intégrer un LLM local dans HousePrice_AI

**Module :** Développement et déploiement d'applications intelligentes – Pr. Soukaina Gouraguine
**Année universitaire :** 2026 – 2027

## 1. Objectif et architecture

L'utilisateur décrit un logement en langage naturel et l'application renvoie un prix estimé en dirhams.

| Étape | Composant | Fichier | Rôle |
|---|---|---|---|
| 1 | Message utilisateur | `app/main.py` | Description libre |
| 2 | LLM local `qwen2.5:1.5b` (Ollama) | `app/nlp.py` | Extrait les caractéristiques en JSON |
| 3 | Pydantic | `app/schemas.py` | Contrôle les types et les contraintes |
| 4 | Pipeline ML de l'atelier 7 | `models/model.joblib` | Estime le prix |

Le LLM ne calcule pas le prix : il interprète la phrase. Le prix vient de la forêt aléatoire de l'atelier 7 (R² = 0,9796).

Les six variables ont été vérifiées dans `src/train.py` : `area_m2`, `bedrooms`, `bathrooms`, `age_years`, `distance_center_km`, `neighborhood`.

**Environnement :** Windows 11, Python 3.14, Ollama 0.40.25, processeur Intel i7-7600U, 16 Go de RAM. Le LLM s'exécute entièrement sur le processeur.

## 2. Installation

Ollama répond sur `http://localhost:11434`, `qwen2.5:1.5b` est téléchargé et `models/model.joblib` existe.

![Ollama et le modèle téléchargé](captures/capture_1_ollama_modele.png)

## 3. Étape 1 – Appeler le LLM

`python -m app.llm_test` envoie une requête POST à Ollama et affiche la réponse.

![Premier appel au LLM](captures/capture_2_premier_appel.png)

La phrase est bien écrite, mais discutable : elle classe les locaux commerciaux et industriels parmi les logements. Un LLM peut donc se tromper avec assurance.

**1. Quel est le rôle d'Ollama ?**
Il télécharge et exécute le modèle de langage sur le PC, et le rend accessible aux programmes par une API HTTP.

**2. À quoi sert l'adresse `http://localhost:11434` ?**
C'est l'adresse du serveur Ollama : `localhost` désigne la machine elle-même et `11434` est le port d'écoute. Python y envoie ses requêtes.

**3. Quelle différence entre le message envoyé et la réponse reçue ?**
Le message envoyé contient la consigne, le nom du modèle et les options. La réponse est un JSON produit par Ollama : le texte généré se trouve dans `message.content`, accompagné de métadonnées.

## 4. Étape 2 – Extraire un JSON

![Extraction JSON](captures/capture_3_extraction_json.png)

**Deux descriptions et leurs JSON extraits**

> Maison à Maarif, 120 m², 3 chambres, 2 salles de bain, 10 ans, à 5,5 km du centre.

```json
{"area_m2": 120, "bedrooms": 3, "bathrooms": 2, "age_years": 10, "distance_center_km": 5.5, "neighborhood": "Maarif"}
```

> Je cherche un appartement de 90 m² avec deux chambres à Casablanca.

```json
{"area_m2": 90, "bedrooms": 2, "bathrooms": null, "age_years": null, "distance_center_km": null, "neighborhood": null}
```

**4. Pourquoi demander un JSON plutôt qu'une phrase ?**
Un programme lit directement des paires clé-valeur. Une phrase devrait être analysée à nouveau, et sa forme change d'une réponse à l'autre.

**5. Pourquoi demander au modèle de ne pas inventer les informations absentes ?**
Une valeur inventée ressemble à une vraie. Elle passerait la validation et fausserait le prix sans que personne ne le remarque.

**6. Que doit faire l'application si la surface ou le quartier manque ?**
Signaler les champs manquants, demander de compléter la description et ne pas lancer la prédiction.

## 5. Étape 3 – Valider avec Pydantic

La première donnée est acceptée. La seconde, identique mais avec une surface de -50, est rejetée.

![Validation réussie et validation rejetée](captures/capture_4_validation_pydantic.png)

**7. Une réponse JSON syntaxiquement correcte est-elle forcément correcte ?**
Non. `{"area_m2": -50}` est un JSON correct, mais une surface négative n'a pas de sens.

**8. Que vérifie Pydantic ? Que ne peut-il pas vérifier ?**
Il vérifie les champs autorisés, les types et les bornes. Il ne compare pas les valeurs à la phrase d'origine : il ne sait pas si elles sont vraies.

**9. Pourquoi traiter les informations manquantes avant la prédiction ?**
Notre pipeline contient un `SimpleImputer` : il remplacerait une surface absente par la médiane et donnerait un prix sans aucune erreur. L'utilisateur croirait ce prix calculé pour son logement.

## 6. Étape 4 – Prédire le prix

![Prédiction finale](captures/capture_5_prediction_complete.png)

Le prix estimé est de **1 778 668,57 MAD**.

**10. Quel composant comprend la phrase ?** Le LLM `qwen2.5:1.5b`, exécuté par Ollama.

**11. Quel composant estime le prix ?** Le pipeline scikit-learn de l'atelier 7 (prétraitement et forêt aléatoire).

**12. Pourquoi transmettre au modèle les mêmes variables que pendant l'entraînement ?**
Le pipeline cherche ses colonnes par leur nom et a appris une relation entre ces colonnes et le prix. Une colonne manquante provoque une erreur, et une variable de sens différent donne un prix faux.

## 7. Étape 5 – Expérimentations

Résultats bruts : `resultats/experiences_ex1-3.json` et `resultats/experiences_ex4.json`, produits par `app/experiences.py`. Les temps excluent le premier chargement du modèle en mémoire.

### Exercice 1 – Même logement, deux formulations

| Champ | Attendu | A (chiffres) | B (en toutes lettres) |
|---|---|---|---|
| area_m2 | 120 | 120 | 120 |
| bedrooms | 3 | 3 | 3 |
| bathrooms | 2 | 2 | 2 |
| age_years | 10 | 10 | 10 |
| distance_center_km | 5,5 | 5,5 | **0,5** |
| neighborhood | Maarif | Maarif | **absent** |
| Temps | | 7,41 s | 5,89 s |

Les deux formulations ne donnent pas les mêmes valeurs. « Cinq kilomètres et demi » est devenu 0,5 : le modèle a retenu le « demi » et perdu le « cinq ». Il a aussi omis le quartier, pourtant cité.

La distance de 0,5 km est fausse mais valide pour Pydantic. Ici, seul l'oubli du quartier a empêché une prédiction erronée.

### Exercice 2 – Informations manquantes

| Message | Extrait | Manquant |
|---|---|---|
| Appartement de 90 m², deux chambres, Casablanca | surface 90, chambres 2 | salles de bain, âge, distance, quartier |
| Grande maison familiale, quartier calme | quartier = « un quartier calme » | surface, chambres, salles de bain, âge, distance |

![Description incomplète](captures/capture_6_description_incomplete.png)

L'application ne doit pas lancer la prédiction, car le prix reposerait sur des valeurs que l'utilisateur n'a pas données. Dans le second message, « un quartier calme » n'est pas un nom de quartier, et le schéma l'accepte pourtant, car c'est une chaîne de caractères. L'atelier 9 corrige cette règle.

### Exercice 3 – Données incohérentes

| Valeur dans le message | Valeur extraite | Résultat |
|---|---|---|
| Surface -120 m² | **120** (signe perdu), âge omis | Acceptée par Pydantic, arrêtée car l'âge manque |
| -3 chambres | **3** (signe perdu) | Acceptée, **prix affiché** : 1 778 668,57 MAD |
| Distance -5,5 km | -5,5 | Rejetée par Pydantic (`ge=0`) |

![Valeur impossible](captures/capture_7_valeur_impossible.png)

Le rejet a lieu à l'étape Pydantic, avant le modèle ML, mais seulement si le LLM conserve la valeur négative. Dans deux cas sur trois, il a supprimé le signe moins et Pydantic a reçu une valeur normale. La validation ne voit pas les erreurs commises avant elle.

### Exercice 4 – Température

Le même message (formulation A) a été envoyé cinq fois par température.

| Essai | Température | Extraction identique ? | Temps (s) | Observation |
|---|---|---|---|---|
| 1 | 0 | Oui | 7,27 | Correcte |
| 2 | 0 | Oui | 7,51 | Correcte |
| 3 | 0 | Oui | 7,50 | Correcte |
| 4 | 0 | Oui | 6,92 | Correcte |
| 5 | 0 | Oui | 7,56 | Correcte |
| 1 | 1 | Oui | 7,64 | Correcte |
| 2 | 1 | Oui | 7,35 | Correcte |
| 3 | 1 | **Non** | 7,62 | Quartier « **Marai** » au lieu de « Maarif » |
| 4 | 1 | Oui | 7,06 | Correcte |
| 5 | 1 | Oui | 8,12 | Correcte |

- **Temps moyen :** 7,35 s à température 0 et 7,56 s à température 1. L'écart est trop faible pour conclure.
- **Variabilité :** les cinq essais à température 0 sont identiques ; un essai sur cinq diffère à température 1.
- **Conséquence :** « Marai » a été accepté et le prix est passé de 1 778 668,57 à **1 797 816,45 MAD**. L'encodeur ignore les catégories inconnues (`handle_unknown="ignore"`), donc aucune erreur n'apparaît.

Pour une extraction, la température 0 est le bon choix. Elle ne garantit pas une répétition parfaite : lors d'un passage précédent, le message « -120 m² » avait donné un âge de 10 ans, alors qu'il est omis dans le passage retenu ici.

## 8. Étape 6 – Tests

| Situation | Résultat observé | Capture |
|---|---|---|
| Description complète | Caractéristiques et prix affichés | 5 |
| Description incomplète | Champs manquants signalés, pas de prédiction | 6 |
| Valeur impossible | Rejetée par Pydantic (distance négative) | 7 |
| Ollama arrêté | Message d'erreur compréhensible | 8 |

![Ollama arrêté](captures/capture_8_ollama_arrete.png)

## 9. Questions de synthèse

**13. Quelle est la différence entre un LLM et un modèle ML spécialisé dans la prédiction numérique ?**
Le LLM est généraliste : il traite et génère du texte. Notre modèle ML est spécialisé : il reçoit six variables et calcule un nombre. Il est petit, rapide, et son erreur est mesurée (erreur moyenne d'environ 96 000 MAD).

**14. Pourquoi utiliser un format JSON pour la réponse du LLM ?**
Il donne des champs nommés que Python lit et que Pydantic valide directement.

**15. Pourquoi valider les données extraites avec Pydantic ?**
La sortie d'un LLM n'est pas garantie. Pydantic arrête les mauvais types, les champs inconnus et les valeurs hors bornes avant la prédiction.

**16. Une donnée acceptée par Pydantic est-elle forcément correcte ? Justifier.**
Non. Nos essais le montrent : la distance 0,5 km au lieu de 5,5 et le quartier « Marai » ont été acceptés.

**17. Quel est le rôle d'Ollama dans l'architecture ?**
Il héberge le LLM sur le poste et répond aux requêtes HTTP de `nlp.py`. Il n'intervient ni dans la validation ni dans le calcul du prix.

**18. Pourquoi le modèle HousePrice_AI doit-il recevoir les mêmes variables que pendant son entraînement ?**
Son prétraitement et ses arbres sont construits sur ces colonnes précises. Avec d'autres variables, il échoue ou donne un résultat sans signification.

**19. Quels sont les risques si le LLM invente une caractéristique absente ?**
L'application affiche un prix crédible mais faux, sans avertissement, et l'utilisateur peut prendre une mauvaise décision.

**20. Quel est l'intérêt d'exécuter le LLM localement ? Quelles sont ses limites ?**
Intérêts : les messages ne partent pas chez un fournisseur externe, aucune clé API ni facturation, et l'application fonctionne hors ligne une fois le modèle téléchargé. Limites : environ 7 secondes par message sur notre processeur, de la mémoire occupée, et un petit modèle moins précis.

## 10. Conclusion

L'application comprend une description simple et affiche un prix. Les essais montrent que la partie fragile est l'extraction : le LLM a perdu des signes négatifs, mal lu un nombre écrit en lettres et déformé un quartier. Pydantic réduit ces risques sans les supprimer. Afficher les valeurs extraites reste utile, car l'utilisateur peut les vérifier.

Les données d'entraînement sont synthétiques : le prix n'est pas une expertise immobilière.

## Annexe – Relancer le projet

```powershell
pip install -r requirements.txt
ollama pull qwen2.5:1.5b
python -m app.llm_test          # étape 1
python -m app.nlp               # étape 2
python -m app.validation_demo   # étape 3
python -m app.main              # étape 4
python -m app.experiences ex1-3 # étape 5, exercices 1 à 3
python -m app.experiences ex4   # étape 5, exercice 4
```

Les mesures ci-dessus utilisent le schéma d'origine (`neighborhood: str`). Depuis l'atelier 9, le schéma n'accepte que les quatre quartiers connus : « Marai » et « un quartier calme » sont maintenant refusés.
