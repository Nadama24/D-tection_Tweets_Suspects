"""
Analyse exploratoire des données (EDA) - Partie 1.

Génère :
- Distribution des classes
- Distribution de la longueur des tweets
- Nuage de mots par classe
- Top mots fréquents

Usage : python src/eda.py
"""
import yaml
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
from wordcloud import WordCloud
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

sns.set_theme(style="whitegrid")


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()
    raw_path = Path(params["preprocess"]["raw_path"])
    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[eda] Chargement de {raw_path} ...")
    df = pd.read_csv(raw_path)

    print("[eda] Variables disponibles :", list(df.columns))
    print("[eda] Valeurs manquantes :\n", df.isna().sum())
    print("[eda] Doublons :", df.duplicated().sum())

    # --- Distribution des classes ---
    plt.figure(figsize=(5, 4))
    counts = df["label"].value_counts().sort_index()
    sns.barplot(x=counts.index.astype(str), y=counts.values, hue=counts.index.astype(str),
                palette="viridis", legend=False)
    plt.title("Distribution des classes")
    plt.xlabel("Label (0 = normal, 1 = suspect)")
    plt.ylabel("Nombre de tweets")
    for i, v in enumerate(counts.values):
        plt.text(i, v + 200, f"{v} ({v / counts.sum():.1%})", ha="center")
    plt.tight_layout()
    plt.savefig(fig_dir / "class_distribution.png", dpi=150)
    plt.close()

    # --- Distribution de la longueur des tweets ---
    df["length"] = df["message"].astype(str).str.len()
    plt.figure(figsize=(6, 4))
    sns.histplot(data=df, x="length", hue="label", bins=40, kde=True, palette="viridis")
    plt.title("Distribution de la longueur des tweets par classe")
    plt.xlabel("Longueur (caractères)")
    plt.tight_layout()
    plt.savefig(fig_dir / "length_distribution.png", dpi=150)
    plt.close()

    # --- Nuages de mots par classe ---
    for label in sorted(df["label"].unique()):
        text = " ".join(df.loc[df["label"] == label, "message"].astype(str).tolist())
        wc = WordCloud(width=800, height=400, background_color="white",
                        stopwords=ENGLISH_STOP_WORDS, max_words=100).generate(text)
        plt.figure(figsize=(8, 4))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title(f"Nuage de mots - label {label}")
        plt.tight_layout()
        plt.savefig(fig_dir / f"wordcloud_label_{label}.png", dpi=150)
        plt.close()

    # --- Top mots fréquents (hors stopwords) ---
    def top_words(series, n=20):
        words = []
        for msg in series.astype(str):
            words.extend([w.lower() for w in msg.split() if w.lower() not in ENGLISH_STOP_WORDS and w.isalpha()])
        return Counter(words).most_common(n)

    plt.figure(figsize=(7, 6))
    tw = top_words(df["message"], 20)
    words, freqs = zip(*tw)
    sns.barplot(x=list(freqs), y=list(words), hue=list(words), palette="mako", legend=False)
    plt.title("Top 20 mots les plus fréquents (corpus complet)")
    plt.xlabel("Fréquence")
    plt.tight_layout()
    plt.savefig(fig_dir / "top_words.png", dpi=150)
    plt.close()

    print(f"[eda] Visualisations sauvegardées dans {fig_dir}/")


if __name__ == "__main__":
    main()
