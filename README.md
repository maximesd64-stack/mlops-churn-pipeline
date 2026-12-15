# churn-mlops — Pipeline MLOps de prédiction du churn

![CI](https://github.com/maximesd64-stack/mlops-churn-pipeline/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Ce projet prédit quels clients d'un opérateur télécom vont résilier leur abonnement (*churn*). Il couvre **tout le cycle de vie du modèle**, pas seulement l'entraînement :

**données → contrat de données → sélection de modèle → seuil métier → registre de modèles → API de prédiction → surveillance de la dérive**

## Fonctionnalités

- **Données synthétiques réalistes** (20 000 clients) dont on connaît le vrai mécanisme de churn. On peut donc vérifier que le modèle retrouve les bons facteurs. Une option simule une population qui a dérivé dans le temps.
- **Contrat de données déclaratif** : colonnes, types, plages, catégories, valeurs manquantes, doublons. L'entraînement est refusé si les données ne le respectent pas.
- **Feature engineering dans le pipeline scikit-learn** : le même code tourne à l'entraînement et en production, donc pas d'écart entre les deux.
- **Sélection de modèle** par validation croisée stratifiée (régression logistique, random forest, gradient boosting). Chaque essai est enregistré dans `runs.jsonl`.
- **Seuil de décision fixé par les coûts métier** (client perdu contre offre de fidélisation), calculé sur des prédictions *out-of-fold* pour ne pas toucher au jeu de test.
- **Évaluation finale unique** sur un jeu de test mis de côté : ROC-AUC, PR-AUC, Brier, précision, rappel, F1, coût par client.
- **Explicabilité** par importance de permutation.
- **Registre de modèles** versionné, avec un stade « production », une **promotion automatique** seulement si le nouveau modèle n'est pas moins bon, et un **contrôle d'intégrité SHA-256** avant chaque chargement.
- **API FastAPI** : prédiction par lots, informations sur le modèle, rechargement à chaud, rapport de dérive.
- **Surveillance de la dérive** par PSI (*Population Stability Index*), à partir d'un profil de référence enregistré avec le modèle.
- 23 tests `pytest`, lint `ruff`, CI GitHub Actions et Docker.

## Architecture

```mermaid
flowchart LR
    G[generate<br/>données] --> V{validate<br/>contrat}
    V -->|invalide| X[arrêt]
    V -->|valide| CV[validation croisée<br/>3 modèles]
    CV --> T[seuil optimal<br/>coûts métier]
    T --> E[évaluation<br/>jeu de test]
    E --> R[(registre<br/>v1, v2, ...)]
    R -->|promotion si<br/>pas de régression| P[production]
    P --> API[API /predict]
    API --> D[/drift<br/>PSI/]
```

| Module | Rôle |
|---|---|
| `data.py` | Générateur de clients synthétiques, avec ou sans dérive |
| `validation.py` | Contrat de données et rapport d'erreurs |
| `features.py` | Feature engineering et définition des modèles |
| `train.py` | Sélection, seuil, évaluation, enregistrement |
| `registry.py` | Versions, promotion, contrôle d'intégrité |
| `drift.py` | Profil de référence et PSI |
| `serve.py` | API de prédiction |
| `cli.py` | Commandes `churn ...` |

## Résultats

Entraînement complet avec `configs/default.toml` (20 000 clients, validation croisée à 5 plis, environ 15 s sur un ordinateur portable).

**Validation croisée (ROC-AUC)**

| Modèle | ROC-AUC |
|---|---|
| **Régression logistique** | **0,829 ± 0,005** |
| Gradient boosting | 0,823 ± 0,005 |
| Random forest | 0,820 ± 0,007 |

La régression logistique gagne. C'est cohérent : les données sont générées par un mécanisme logistique, donc un modèle plus complexe n'apporte rien. Le pipeline choisit le modèle sur les mesures, pas par habitude.

**Jeu de test (4 000 clients jamais vus)**

| Métrique | Valeur |
|---|---|
| ROC-AUC | 0,835 |
| PR-AUC | 0,672 |
| Rappel / précision au seuil choisi | 0,946 / 0,441 |
| **Coût moyen par client** | **19,49 €** (contre **91,12 €** sans modèle) |

Le seuil retenu est **0,13**. Il est bas parce que rater un client qui part coûte 300 €, alors qu'une offre envoyée pour rien coûte 40 €. Le modèle contacte donc largement. Avec ces coûts, il divise par 4,7 le coût du churn.

**Facteurs les plus importants** (importance de permutation) : type de contrat, ancienneté, appels au support, type de connexion internet. Ce sont bien les facteurs utilisés pour générer les données.

**Dérive** sur un nouveau lot simulé (hausse de prix, plus de contrats sans engagement) :

```text
Drift against training data of v1: WARN
  monthly_charges      PSI=0.1104   warn
  contract             PSI=0.1066   warn
  tenure_months        PSI=0.0288   ok
  ...
```

## Installation

```bash
git clone https://github.com/maximesd64-stack/mlops-churn-pipeline.git
cd mlops-churn-pipeline
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -e ".[dev]"
```

## Utilisation

```bash
churn generate --out data/generated/customers.csv          # 1. données
churn validate data/generated/customers.csv                # 2. contrat
churn --config configs/default.toml train data/generated/customers.csv   # 3. entraînement
churn models                                               # 4. registre
churn generate --drift --seed 7 --rows 5000 --out data/generated/batch.csv
churn drift data/generated/batch.csv                       # 5. surveillance
churn serve --port 8000                                    # 6. API
```

Pour remettre en production une ancienne version : `churn promote 1`, puis `POST /reload` sur l'API.

### API

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/health` | État du service et version en production |
| `GET` | `/model` | Type, seuil, métriques et principaux facteurs du modèle |
| `POST` | `/predict` | Probabilité de churn, décision et niveau de risque pour 1 à 5 000 clients |
| `POST` | `/drift` | PSI de chaque variable pour un lot de clients |
| `POST` | `/reload` | Recharge le modèle en production sans redémarrer |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "customers": [{
    "customer_id": "C-1", "tenure_months": 2, "contract": "month_to_month",
    "monthly_charges": 95.0, "total_charges": 190.0, "internet_service": "fiber",
    "payment_method": "electronic_check", "support_calls_90d": 5, "num_products": 1,
    "paperless_billing": true, "senior": false
  }]
}'
```

Les entrées sont validées par Pydantic : une catégorie inconnue ou une valeur hors plage renvoie une erreur 422 explicite.

### Docker

L'image sert les modèles d'un registre monté en volume :

```bash
docker build -t churn-mlops .
docker run -p 8000:8000 -v "$(pwd)/artifacts:/app/artifacts" churn-mlops
```

## Choix techniques

- **Seuil métier plutôt que 0,5.** Le seuil de 0,5 suppose que les deux erreurs coûtent pareil. Ici, le seuil minimise le coût attendu, qu'on peut changer dans la configuration.
- **Seuil calculé sur des prédictions out-of-fold.** Le choisir sur le jeu de test gonflerait artificiellement les résultats. Le jeu de test sert une seule fois, à la fin.
- **Pas de régression en production.** Une nouvelle version n'est promue que si son ROC-AUC de test n'est pas inférieur à celui de la version en production (moins une tolérance). Le test `test_worse_model_is_not_promoted` le vérifie avec des étiquettes mélangées.
- **Intégrité des modèles.** Les fichiers joblib sont des pickles, et charger un pickle peut exécuter du code. Leur empreinte SHA-256 est vérifiée avant chaque chargement.
- **Profil de dérive enregistré avec le modèle.** Surveiller un lot ne demande pas les données d'entraînement. Les valeurs manquantes ont leur propre case, donc une hausse des valeurs nulles est aussi détectée.

## Limites et pistes

- Le registre est local. En entreprise, on utiliserait MLflow ou un registre cloud, avec la même logique de promotion.
- La dérive mesure les entrées. Pour suivre la performance réelle, il faut les vrais résultats (le client est-il parti ?), qui arrivent avec plusieurs semaines de retard.
- Pistes : calibration des probabilités, optimisation des hyperparamètres (Optuna), réentraînement planifié quand la dérive dépasse un seuil.

## Tests

```bash
pytest          # 23 tests, environ 5 s
ruff check .
```

## Licence

MIT. Toutes les données sont synthétiques.
