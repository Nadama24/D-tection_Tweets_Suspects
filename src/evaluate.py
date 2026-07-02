"""
Évaluation finale du meilleur modèle sur le jeu de test (Parties 5 et 6).

Produit :
- Métriques : accuracy, precision, recall, F1-score
- Matrice de confusion
- Courbe ROC + AUC

Étape DVC : evaluate
Usage : python src/evaluate.py
"""
import json
import yaml
import joblib
import pandas as pd
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score, classification_report
)


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_scores(model, X):
    """Retourne des scores de probabilité, que le modèle ait predict_proba ou decision_function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        return model.decision_function(X)
    else:
        raise ValueError("Le modèle ne fournit ni predict_proba ni decision_function.")


def main():
    params = load_params()
    threshold = params["evaluate"]["threshold"]

    feat_dir = Path("data/features")
    models_dir = Path("models")
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    X_test = sp.load_npz(feat_dir / "X_test.npz")
    y_test = pd.read_csv(feat_dir / "y_test.csv")["label"]

    model = joblib.load(models_dir / "best_model.joblib")
    with open(models_dir / "best_model_name.txt") as f:
        best_name = f.read().strip()

    print(f"[evaluate] Évaluation du modèle : {best_name}")

    y_scores = get_scores(model, X_test)
    y_pred = (y_scores >= threshold).astype(int)

    metrics = {
        "model": best_name,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_scores)),
    }

    print("[evaluate] Métriques :")
    for k, v in metrics.items():
        if k != "model":
            print(f"  {k}: {v:.4f}")

    print("\n[evaluate] Rapport de classification complet :")
    print(classification_report(y_test, y_pred))

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # --- Matrice de confusion ---
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal (0)", "Suspect (1)"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Matrice de confusion - {best_name}")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    # --- Courbe ROC ---
    fpr, tpr, _ = roc_curve(y_test, y_scores)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Hasard")
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title(f"Courbe ROC - {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "roc_curve.png", dpi=150)
    plt.close()

    print(f"[evaluate] Figures sauvegardées dans {fig_dir}/")
    print(f"[evaluate] Métriques sauvegardées -> reports/metrics.json")


if __name__ == "__main__":
    main()
