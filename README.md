# Détection de Tweets Suspects — Git & DVC

Projet d'examen final : pipeline complet de Machine Learning pour classifier des
tweets comme **suspects (1)** ou **normaux (0)**, avec gestion du cycle de vie
des données et des modèles via **DVC**.

## 📁 Structure du dépôt

```
detection-tweets-suspects/
├── data/
│   ├── raw/              # Dataset brut (versionné par DVC, pas Git)
│   ├── processed/        # train.csv / test.csv après nettoyage (généré par DVC)
│   └── features/         # Matrices TF-IDF (généré par DVC)
├── src/
│   ├── eda.py            # Partie 1 - Exploration des données
│   ├── preprocess.py     # Partie 1 - Nettoyage texte + split train/test
│   ├── featurize.py      # Partie 3 - Vectorisation TF-IDF
│   ├── train.py          # Partie 4 - Déséquilibre + comparaison de modèles
│   ├── optimize.py       # Partie 6 - Recherche d'hyperparamètres
│   └── evaluate.py       # Parties 5/6 - Métriques, matrice de confusion, ROC/AUC
├── app/
│   ├── streamlit_app.py  # Partie 7 - Option A : interface Streamlit
│   └── api.py            # Partie 7 - Option B : API FastAPI
├── models/                # Modèles entraînés (généré par DVC, pas Git)
├── reports/
│   ├── figures/           # Visualisations générées
│   ├── metrics.json       # Métriques finales
│   ├── model_comparison.json
│   └── report_template.md # Trame du rapport (Partie 8)
├── params.yaml            # Tous les hyperparamètres du pipeline
├── dvc.yaml                # Définition du pipeline DVC
├── dvc.lock                 # État figé du pipeline (généré par dvc repro)
└── requirements.txt
```

## 🔧 Installation

```bash
git clone <url-du-depot>
cd detection-tweets-suspects
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 📦 Récupération des données et modèles (DVC)

Le dataset brut et les modèles entraînés ne sont **pas** stockés sur Git mais
sur le stockage distant DVC.

```bash
dvc pull
```

> Le remote DVC configuré par défaut (`localstorage`) est un dossier local de
> démonstration. Pour un usage en équipe, remplacez-le par un stockage partagé
> (Google Drive, S3, etc.) :
> ```bash
> dvc remote add -d storage <url-du-stockage>
> dvc push
> ```

## ▶️ Reproduire le pipeline complet

```bash
dvc repro
```

Cela exécute dans l'ordre les étapes suivantes (définies dans `dvc.yaml`) :

| Étape | Script | Description |
|---|---|---|
| `eda` | `src/eda.py` | Visualisations exploratoires (distribution des classes, longueur, wordclouds) |
| `preprocess` | `src/preprocess.py` | Nettoyage du texte + split train/test stratifié |
| `featurize` | `src/featurize.py` | Vectorisation TF-IDF (1-2 grammes) |
| `optimize` | `src/optimize.py` | Grid Search sur le modèle configuré dans `params.yaml` |
| `train` | `src/train.py` | Gestion du déséquilibre + comparaison de 4 algorithmes (validation croisée) |
| `evaluate` | `src/evaluate.py` | Métriques finales, matrice de confusion, courbe ROC/AUC |

Chaque étape ne se relance que si ses dépendances (code, données, paramètres)
ont changé — c'est tout l'intérêt de DVC.

## ⚙️ Modifier les paramètres

Tous les choix (taille du split, méthode de vectorisation, stratégie de
rééquilibrage, modèles à comparer, etc.) se modifient dans `params.yaml`,
puis :

```bash
dvc repro
git add params.yaml dvc.lock
git commit -m "Mise à jour des paramètres d'entraînement"
```

## 📊 Résultats obtenus (run de référence)

Voir `reports/metrics.json` et `reports/model_comparison.json`. Sur ce run :

- **Meilleur modèle (validation croisée, F1)** : Linear SVM
- **Sur le jeu de test** : Accuracy ≈ 0.97, F1 ≈ 0.985, AUC ≈ 0.93
- Voir `reports/figures/` pour la matrice de confusion et la courbe ROC.

⚠️ **Point d'attention (à discuter dans le rapport)** : le dataset fourni
correspond en réalité au format du corpus **Sentiment140** (sentiment
positif/négatif), réutilisé ici comme proxy pour la détection de tweets
suspects. Les classes sont fortement déséquilibrées (~90 % / 10 %) et le
modèle a tendance à favoriser la classe majoritaire sur des tweets neutres.
Ce point doit être discuté dans la partie « Limites » du rapport (Partie 8).

## 🚀 Déploiement

### Option A — Application Streamlit
```bash
streamlit run app/streamlit_app.py
```

### Option B — API FastAPI
```bash
uvicorn app.api:app --reload --port 8000
```
Exemple d'appel :
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Click here NOW to claim your free prize!!!"}'
```

## ✅ Checklist de conformité au sujet

- [x] Exploration + prétraitement (Partie 1)
- [x] Git + DVC : dataset versionné, pipeline reproductible (`dvc pull` / `dvc repro`) (Partie 2)
- [x] Représentation TF-IDF justifiée (Partie 3)
- [x] Gestion du déséquilibre + comparaison de 4 modèles (Partie 4)
- [x] Validation croisée + métriques (Accuracy/Precision/Recall/F1) (Partie 5)
- [x] Matrice de confusion, courbe ROC, AUC, Grid Search (Partie 6)
- [x] Déploiement Streamlit **et** API FastAPI (Partie 7)
- [x] Trame de rapport fournie (Partie 8) — voir `reports/report_template.md`
