# Compte rendu – Atelier 9 : fiabiliser et préparer le déploiement de HousePrice_AI

**Module :** Développement et déploiement d'applications intelligentes – Pr. Soukaina Gouraguine
**Année universitaire :** 2026 – 2027
**Dépôt :** https://github.com/sihadi/TP7_HousePrice_AI

## 1. Résultats en bref

| Contrôle | Résultat |
|---|---|
| Ruff | Aucun problème |
| Pytest | 16 tests réussis sur 16 |
| `valid_rate` | 0,875 (7 réponses sur 8) |
| `field_accuracy` | 0,917 (44 champs sur 48) |
| `avg_seconds` | 6,23 s par description |
| API | `/health` et `/estimate` fonctionnent |
| Docker | Image construite, conteneur testé avec une estimation réelle |
| GitHub Actions | Workflow réussi (vert) : 14 tests réussis, 2 ignorés |

## 2. Fichiers ajoutés

| Fichier | Rôle |
|---|---|
| `tests/test_app.py` | Tests automatiques avec un faux LLM |
| `tests/jeu_evaluation.json` | Huit phrases et leurs valeurs attendues |
| `app/evaluate.py` | Mesure du vrai Qwen |
| `app/api.py` | API FastAPI |
| `Dockerfile`, `.dockerignore` | Construction de l'image |
| `.github/workflows/ci.yml` | Intégration continue |
| `requirements-app.txt`, `requirements-dev.txt` | Dépendances de l'application et des tests |

## 3. Étape 1 – Tester sans le vrai LLM

Dans les tests, `extract_raw_features` est remplacée par une fonction qui renvoie un JSON préparé. Ollama n'est jamais appelé.

Le test demandé vérifie qu'une distance négative est refusée. Il a été étendu à d'autres valeurs impossibles :

```python
@pytest.mark.parametrize("champ, valeur", [
    ("distance_center_km", -4), ("area_m2", -90), ("area_m2", 0),
    ("bedrooms", -1), ("bedrooms", 21), ("age_years", 201), ("area_m2", "grande"),
])
def test_valeur_impossible_refusee(faux_llm, champ, valeur):
    faux_llm(**{champ: valeur})
    with pytest.raises(ValidationError) as erreur:
        nlp.extract_features("peu importe")
    assert erreur.value.errors()[0]["loc"] == (champ,)
```

![Ruff et Pytest au vert](captures/capture_2_pytest_vert.png)

**Pourquoi les tests utilisent-ils un faux LLM plutôt que Qwen ?**
Pour être rapides, répétables et indépendants d'Ollama. Les 16 tests durent environ 3 secondes, alors qu'un seul appel à Qwen en prend 6. Si un test échoue, la cause est dans notre code.

**Que ne peut-on pas mesurer avec un faux LLM ?**
La qualité réelle de l'extraction, le temps de réponse de Qwen et sa variabilité.

**Quelle différence entre PASSED et SKIPPED ?**
PASSED : le test a été exécuté et le comportement est correct. SKIPPED : le test n'a pas été exécuté, donc il ne prouve rien. Dans une copie du projet sans `model.joblib`, deux tests qui ont besoin du modèle sont ignorés :

![Tests ignorés sans le modèle](captures/capture_6_tests_sans_modele.png)

## 4. Étape 2 – Mesurer le vrai LLM

`python -m app.evaluate` envoie huit phrases à Qwen (température 0) et compare chaque champ à sa valeur attendue. Une information absente de la phrase doit valoir `null`. Le premier chargement du modèle n'est pas compté dans le temps.

![Évaluation de Qwen](captures/capture_3_evaluation_llm.png)

| Phrase (résumé) | Score | Erreur |
|---|---|---|
| Appartement 90 m², Maarif | 6/6 | |
| Maison 150 m², Sidi Maarouf | 6/6 | |
| Studio 35 m², Ain Sebaa | 6/6 | |
| Villa, nombres en toutes lettres, Centre | 5/6 | Âge « deux ans » oublié |
| Appartement 75 m², abréviations « ch. », « sdb » | 6/6 | |
| Appartement neuf (0 an), Sidi Maarouf | 5/6 | Âge 0 rendu comme absent |
| 90 m², deux chambres, à Maarif | 5/6 | Quartier oublié |
| Grande maison, quartier calme | 5/6 | Quartier « un quartier calme » |

Huit phrases suffisent pour repérer des types d'erreurs, pas pour estimer précisément la qualité du modèle.

**Exemple d'erreur d'extraction**

> Je cherche une grande maison familiale dans un quartier calme.

- **Attendu :** `neighborhood = null`
- **Obtenu :** `neighborhood = "un quartier calme"`
- **Explication :** le modèle a repéré le mot « quartier » et recopié l'expression, sans distinguer une description d'un nom de lieu. La règle de l'étape 3 refuse cette valeur.

**Quelle phrase a obtenu le moins bon résultat ?**
Quatre phrases ont le même score de 5/6. La plus problématique est « quartier calme » : c'est la seule où le modèle fournit une valeur fausse, et la seule refusée par Pydantic. Dans les trois autres, il oublie une information, et l'application demande alors de la compléter.

**Pourquoi cette mesure doit-elle être séparée des tests unitaires ?**
Elle est lente, dépend d'Ollama et donne un taux, pas un verdict. Un résultat de 92 % ne signifie pas que le code est cassé.

**Que risque-t-il de se passer si le LLM invente un quartier ?**
Si le quartier est inconnu, l'encodeur l'ignore et le prix est faux sans message d'erreur. Nous l'avons observé à l'atelier 8 : « Marai » a donné 1 797 816 MAD au lieu de 1 778 669 MAD. S'il invente un quartier connu, même la nouvelle règle ne le détecte pas.

## 5. Étape 3 – Corriger une règle métier

**Rouge.** Le schéma acceptait n'importe quelle chaîne (`neighborhood: str | None`). Deux tests ont été écrits avant la correction : « Casablanca » doit être refusé, et la liste des quartiers doit être celle du modèle. Ils échouent.

![Tests en échec](captures/capture_1_pytest_rouge.png)

**Correction.** Seuls les quartiers vus à l'entraînement sont acceptés :

```python
Quartier = Literal["Ain Sebaa", "Centre", "Maarif", "Sidi Maarouf"]
...
neighborhood: Quartier | None = None
```

**Vert.** Les 16 tests passent (capture de l'étape 1).

La liste n'a pas été recopiée d'un exemple. Un test la compare aux catégories enregistrées dans l'encodeur de `model.joblib`. Si le modèle est réentraîné avec d'autres quartiers, ce test échouera et rappellera de mettre le schéma à jour.

**Pourquoi écrire un test pour décrire le comportement attendu ?**
Il fixe la règle de façon précise et vérifiable. Le voir échouer d'abord prouve qu'il détecte le problème ; il empêche ensuite l'erreur de revenir.

**Pourquoi une chaîne valide peut-elle être refusée par une règle métier ?**
Le type indique seulement que c'est du texte. « Casablanca » est du texte, mais c'est une ville, et le modèle n'a appris aucun prix pour cette catégorie.

## 6. Étape 4 – API et Docker

### API

`uvicorn app.api:app --port 8000` expose deux routes :

| Route | Réponse |
|---|---|
| `GET /health` | Le service répond, et le modèle ML est présent ou non |
| `POST /estimate` | Caractéristiques et prix (200), données refusées ou incomplètes (422), Ollama injoignable (503) |

![Documentation de l'API](captures/capture_4_api_docs.png)

La première demande est acceptée et estimée à 1 276 743,10 MAD. La seconde (« un quartier calme ») est refusée.

![Appels à l'API](captures/capture_5_api_estimate.png)

### Docker

Le `Dockerfile` part de `python:3.14-slim`, installe `requirements-app.txt`, copie `app/` et lance Uvicorn sur le port 8000. Le modèle n'est pas copié dans l'image : il est monté au lancement.

```powershell
docker build -t housepriceai:1.0 .
docker run -d --name housepriceai -p 8001:8000 -v "${PWD}/models:/srv/models:ro" housepriceai:1.0
```

Le port 8001 du PC est utilisé car le port 8000 est déjà pris par un autre projet.

Le conteneur répond sur `/health` et estime le même appartement à 1 276 743,10 MAD, comme l'API lancée sans Docker. Il joint donc bien Ollama sur le PC.

![Conteneur Docker en fonctionnement](captures/capture_8_docker.png)

**À quoi sert `/health` ?**
À savoir si le service est démarré et répond, sans lancer d'estimation. C'est un *smoke test*, utilisable par un outil de surveillance. Il ne prouve pas que Qwen répond correctement.

**Quelle différence entre une image Docker et un conteneur ?**
L'image est le modèle figé : application et dépendances. Le conteneur est une exécution de cette image. Une même image peut lancer plusieurs conteneurs.

**Pourquoi l'adresse d'Ollama peut-elle changer avec Docker ?**
Dans un conteneur, `localhost` désigne le conteneur, où Ollama n'est pas installé. Il faut viser le PC avec `host.docker.internal`. L'adresse est donc lue dans la variable d'environnement `OLLAMA_URL`.

## 7. Étape 5 – Intégration continue

Le workflow `.github/workflows/ci.yml` exécute ces étapes sur une machine Ubuntu :

1. récupérer le code ;
2. installer Python 3.14 et les dépendances ;
3. lancer `ruff check app tests` ;
4. lancer `python -m pytest -v`.

Le modèle est géré par DVC et n'est pas dans Git. Sur GitHub, les deux tests qui en dépendent sont donc SKIPPED, comme dans la capture de l'étape 1.

Le premier envoi sur `master` a déclenché le workflow. Il a réussi en 39 secondes : Ruff ne signale rien, 14 tests réussissent et 2 sont ignorés.

![Workflow réussi dans l'onglet Actions](captures/capture_7_github_actions.png)

Lien : https://github.com/sihadi/TP7_HousePrice_AI/actions/runs/51420637448

**Qu'est-ce qui déclenche le workflow ?**
Un `push` ou une `pull request`, comme indiqué dans la section `on:` du fichier.

**Pourquoi automatiser les tests après chaque modification ?**
Pour détecter une régression tout de suite, sans dépendre de la mémoire du développeur, et sur une machine autre que la sienne.

**La CI garantit-elle que Qwen donnera toujours une bonne réponse ?**
Non. Elle utilise un faux LLM : elle vérifie notre code. La qualité de Qwen se mesure avec `app.evaluate`.

## 8. Conclusion

Les trois contrôles se complètent : Pytest vérifie le code, le jeu d'évaluation mesure Qwen, et la CI relance les vérifications à chaque envoi. La règle sur les quartiers bloque une erreur qui faussait le prix sans avertissement.

Il reste une limite : une valeur plausible mais fausse, comme 0,5 km au lieu de 5,5 km, passe tous les contrôles. Afficher les caractéristiques extraites permet à l'utilisateur de la repérer.
