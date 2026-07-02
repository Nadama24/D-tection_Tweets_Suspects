"""
Construction et comparaison des modèles (Partie 4).

- Gestion du déséquilibre des classes (class_weight / SMOTE / undersampling)
- Entraînement de plusieurs algorithmes
- Validation croisée
- Sélection du meilleur modèle (F1-score) -> sauvegardé pour l'évaluation

Étape DVC : train
Usage : python src/train.py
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

MODEL_REGISTRY = {
    "logistic_regression": lambda cw, rs: LogisticRegression(
        max_iter=1000, class_weight=cw, random_state=rs
    ),
    "naive_bayes": lambda cw, rs: MultinomialNB(),
    "random_forest": lambda cw, rs: RandomForestClassifier(
        n_estimators=100, max_depth=30, class_weight=cw, random_state=rs, n_jobs=-1
    ),
    "linear_svm": lambda cw, rs: CalibratedClassifierCV(
        LinearSVC(class_weight=cw, random_state=rs, max_iter=5000), cv=3
    ),
}


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_imbalance_strategy(X, y, strategy: str, random_state: int):
    """Retourne (X, y, class_weight) selon la stratégie choisie.
    Naive Bayes ne supporte pas les valeurs négatives -> SMOTE/undersampling
    s'appliquent sur la matrice TF-IDF (valeurs positives), donc compatibles.
    """
    if strategy == "class_weight":
        return X, y, "balanced"
    elif strategy == "smote":
        sm = SMOTE(random_state=random_state)
        X_res, y_res = sm.fit_resample(X, y)
        return X_res, y_res, None
    elif strategy == "undersample":
        rus = RandomUnderSampler(random_state=random_state)
        X_res, y_res = rus.fit_resample(X, y)
        return X_res, y_res, None
    elif strategy == "none":
        return X, y, None
    else:
        raise ValueError(f"Stratégie de déséquilibre inconnue : {strategy}")


def main():
    params = load_params()
    train_params = params["train"]
    rs = train_params["random_state"]

    feat_dir = Path("data/features")
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    X_train = sp.load_npz(feat_dir / "X_train.npz")
    y_train = pd.read_csv(feat_dir / "y_train.csv")["label"]

    strategy = train_params["imbalance_strategy"]
    print(f"[train] Stratégie de déséquilibre : {strategy}")
    X_res, y_res, class_weight = apply_imbalance_strategy(X_train, y_train, strategy, rs)
    print(f"[train] Distribution après resampling :\n{pd.Series(y_res).value_counts()}")

    cv = StratifiedKFold(n_splits=train_params["cv_folds"], shuffle=True, random_state=rs)

    results = {}
    fitted_models = {}

    for name in train_params["models"]:
        print(f"[train] Entraînement : {name} ...")
        build_fn = MODEL_REGISTRY[name]
        model = build_fn(class_weight, rs)

        cv_scores = cross_val_score(model, X_res, y_res, cv=cv, scoring="f1", n_jobs=-1)
        model.fit(X_res, y_res)

        results[name] = {
            "cv_f1_mean": float(cv_scores.mean()),
            "cv_f1_std": float(cv_scores.std()),
        }
        fitted_models[name] = model
        print(f"[train]   F1 (CV {train_params['cv_folds']}-fold) = "
              f"{cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    best_name = max(results, key=lambda k: results[k]["cv_f1_mean"])
    print(f"[train] Meilleur modèle (validation croisée) : {best_name}")

    for name, model in fitted_models.items():
        joblib.dump(model, models_dir / f"model_{name}.joblib")
    joblib.dump(fitted_models[best_name], models_dir / "best_model.joblib")

    with open(models_dir / "best_model_name.txt", "w") as f:
        f.write(best_name)

    with open("reports/model_comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"[train] Comparaison des modèles sauvegardée -> reports/model_comparison.json")
    print(f"[train] Meilleur modèle sauvegardé -> models/best_model.joblib")


if __name__ == "__main__":
    main()
