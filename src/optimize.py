"""
Optimisation des hyperparamètres (Partie 6) via Grid Search / Random Search.

Étape DVC : optimize
Usage : python src/optimize.py
"""
import json
import yaml
import joblib
import pandas as pd
import scipy.sparse as sp
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from train import apply_imbalance_strategy, load_params

PARAM_GRIDS = {
    "logistic_regression": {
        "estimator": LogisticRegression(max_iter=1000),
        "grid": {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l2"],
            "class_weight": ["balanced", None],
        },
    },
    "naive_bayes": {
        "estimator": MultinomialNB(),
        "grid": {
            "alpha": [0.1, 0.5, 1.0, 2.0],
        },
    },
    "random_forest": {
        "estimator": RandomForestClassifier(n_jobs=-1),
        "grid": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 20, 40],
            "class_weight": ["balanced", None],
        },
    },
    "linear_svm": {
        "estimator": LinearSVC(max_iter=5000),
        "grid": {
            "C": [0.01, 0.1, 1, 10],
            "class_weight": ["balanced", None],
        },
    },
}


def main():
    params = load_params()
    opt_params = params["optimize"]
    train_params = params["train"]
    rs = train_params["random_state"]

    model_name = opt_params["model_to_tune"]
    if model_name not in PARAM_GRIDS:
        raise ValueError(f"Pas de grille définie pour {model_name}")

    feat_dir = Path("data/features")
    models_dir = Path("models")

    X_train = sp.load_npz(feat_dir / "X_train.npz")
    y_train = pd.read_csv(feat_dir / "y_train.csv")["label"]

    strategy = train_params["imbalance_strategy"]
    X_res, y_res, _ = apply_imbalance_strategy(X_train, y_train, strategy, rs)

    spec = PARAM_GRIDS[model_name]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=rs)

    print(f"[optimize] Recherche d'hyperparamètres ({opt_params['search_type']}) pour {model_name} ...")
    if opt_params["search_type"] == "grid":
        search = GridSearchCV(spec["estimator"], spec["grid"], scoring="f1", cv=cv, n_jobs=-1)
    else:
        search = RandomizedSearchCV(
            spec["estimator"], spec["grid"], scoring="f1", cv=cv,
            n_iter=opt_params["n_iter"], random_state=rs, n_jobs=-1,
        )

    search.fit(X_res, y_res)

    print(f"[optimize] Meilleurs paramètres : {search.best_params_}")
    print(f"[optimize] Meilleur score F1 (CV) : {search.best_score_:.4f}")

    joblib.dump(search.best_estimator_, models_dir / f"model_{model_name}_optimized.joblib")

    result = {
        "model": model_name,
        "search_type": opt_params["search_type"],
        "best_params": search.best_params_,
        "best_f1_cv": float(search.best_score_),
    }
    with open("reports/optimization_result.json", "w") as f:
        json.dump(result, f, indent=2)

    print("[optimize] Résultat sauvegardé -> reports/optimization_result.json")


if __name__ == "__main__":
    main()
