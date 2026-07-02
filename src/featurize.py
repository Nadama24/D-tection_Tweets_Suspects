"""
Représentation numérique des tweets (Partie 3).

Approche retenue : TF-IDF (1-2 grammes).
Justification : sur des tweets courts (73 caractères en moyenne), TF-IDF offre
un excellent compromis performance/coût par rapport à des embeddings denses
(Word2Vec/BERT), tout en restant interprétable et rapide à entraîner pour
3+ algorithmes classiques. Une option Bag-of-Words est aussi disponible via
params.yaml pour comparaison.

Étape DVC : featurize
Usage : python src/featurize.py
"""
import yaml
import joblib
import pandas as pd
import scipy.sparse as sp
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()
    feat_params = params["featurize"]
    processed_dir = Path(params["preprocess"]["output_dir"])
    output_dir = Path("data/features")
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(processed_dir / "train.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")
    train_df["clean_message"] = train_df["clean_message"].fillna("")
    test_df["clean_message"] = test_df["clean_message"].fillna("")

    ngram_range = (feat_params["ngram_min"], feat_params["ngram_max"])

    if feat_params["method"] == "tfidf":
        vectorizer = TfidfVectorizer(
            max_features=feat_params["max_features"],
            ngram_range=ngram_range,
            min_df=feat_params["min_df"],
            stop_words="english",
        )
    elif feat_params["method"] == "bow":
        vectorizer = CountVectorizer(
            max_features=feat_params["max_features"],
            ngram_range=ngram_range,
            min_df=feat_params["min_df"],
            stop_words="english",
        )
    else:
        raise ValueError(f"Méthode de featurisation inconnue : {feat_params['method']}")

    print(f"[featurize] Vectorisation ({feat_params['method']}, ngram={ngram_range}) ...")
    X_train = vectorizer.fit_transform(train_df["clean_message"])
    X_test = vectorizer.transform(test_df["clean_message"])

    print(f"[featurize] X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")

    sp.save_npz(output_dir / "X_train.npz", X_train)
    sp.save_npz(output_dir / "X_test.npz", X_test)
    train_df["label"].to_csv(output_dir / "y_train.csv", index=False)
    test_df["label"].to_csv(output_dir / "y_test.csv", index=False)

    joblib.dump(vectorizer, models_dir / "vectorizer.joblib")
    print(f"[featurize] Vectorizer sauvegardé -> {models_dir / 'vectorizer.joblib'}")


if __name__ == "__main__":
    main()
