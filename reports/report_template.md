# Rapport — Détection de Tweets Suspects avec Git et DVC

*Trame à compléter et exporter en PDF pour la remise finale.*

## 1. Introduction

### 1.1 Présentation du problème
- Contexte : modération de contenu sur les réseaux sociaux.
- Objectif : classifier automatiquement un tweet comme suspect ou normal.
- Enjeux : déséquilibre des classes, ambiguïté du langage informel, passage à l'échelle.

## 2. Méthodologie

### 2.1 Données
- Dataset : 60 000 tweets, 2 colonnes (`message`, `label`).
- Distribution des classes : ~90 % classe 1, ~10 % classe 0 *(à illustrer avec
  `reports/figures/class_distribution.png`)*.
- ⚠️ À discuter : le format correspond au corpus Sentiment140 (sentiment
  positif/négatif) réutilisé comme proxy de la notion de "suspect".

### 2.2 Prétraitement
- Minuscules, suppression des URLs, mentions, caractères spéciaux.
- Suppression des doublons (293 doublons détectés).
- Split stratifié 80/20.
- *(Voir `src/preprocess.py`)*

### 2.3 Représentation
- TF-IDF, 1-2 grammes, 20 000 features max.
- Justification : tweets courts (73 caractères en moyenne), TF-IDF rapide et
  performant pour ce volume sans nécessiter de pré-entraînement.

### 2.4 Modèles utilisés
- Logistic Regression, Naive Bayes, Random Forest, Linear SVM.
- Gestion du déséquilibre : `class_weight="balanced"`.
- Validation croisée stratifiée (3 folds).

## 3. Résultats

### 3.1 Comparaison des modèles
*(Insérer le tableau depuis `reports/model_comparison.json`)*

| Modèle | F1 (CV) |
|---|---|
| Logistic Regression | ... |
| Naive Bayes | ... |
| Random Forest | ... |
| Linear SVM | ... |

### 3.2 Modèle retenu et métriques finales
*(Insérer les valeurs depuis `reports/metrics.json`)*

- Accuracy : ...
- Precision : ...
- Recall : ...
- F1-score : ...
- AUC : ...

### 3.3 Visualisations
- Matrice de confusion : `reports/figures/confusion_matrix.png`
- Courbe ROC : `reports/figures/roc_curve.png`
- Optimisation des hyperparamètres : `reports/optimization_result.json`

## 4. Discussion

### 4.1 Limites du projet
- Étiquetage du dataset discutable (cf. note ci-dessus).
- TF-IDF ne capture pas le contexte sémantique (contrairement à BERT).
- Random Forest entraîné avec un nombre réduit d'arbres pour des raisons de
  temps de calcul (environnement à 1 cœur CPU) — à ré-entraîner avec plus de
  ressources pour un résultat de production.

### 4.2 Difficultés rencontrées
- Déséquilibre des classes.
- Compromis temps de calcul / nombre de folds de validation croisée.

### 4.3 Perspectives d'amélioration
- Tester des embeddings contextuels (BERT, Sentence Transformers).
- Affiner l'étiquetage avec une vraie notion de "suspect" (spam, désinformation, haine).
- Déploiement cloud + CI/CD + monitoring (cf. section Bonus du sujet).

## 5. Annexes
- Captures d'écran : pipeline DVC (`dvc dag`), interface Streamlit, test API.
