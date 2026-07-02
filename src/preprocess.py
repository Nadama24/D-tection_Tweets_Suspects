"""
Prétraitement des tweets : nettoyage de texte + split train/test.

Étape DVC : preprocess
Usage : python src/preprocess.py
"""
import re
import string
import yaml
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

URL_RE = re.compile(r"http\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_SYMBOL_RE = re.compile(r"#")
NON_ALPHA_RE = re.compile(r"[^a-zà-öø-ÿ\s']")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Nettoie un tweet : minuscules, suppression URLs/mentions/caractères spéciaux."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_SYMBOL_RE.sub("", text)          # garde le mot du hashtag, retire le '#'
    text = NON_ALPHA_RE.sub(" ", text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()["preprocess"]

    raw_path = Path(params["raw_path"])
    output_dir = Path(params["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[preprocess] Chargement de {raw_path} ...")
    df = pd.read_csv(raw_path)

    n_before = len(df)
    df = df.dropna(subset=["message", "label"]).reset_index(drop=True)

    if params.get("drop_duplicates", True):
        df = df.drop_duplicates(subset=["message"]).reset_index(drop=True)

    print(f"[preprocess] Nettoyage du texte ({len(df)} lignes) ...")
    df["clean_message"] = df["message"].apply(clean_text)

    min_len = params.get("min_length", 3)
    df = df[df["clean_message"].str.len() >= min_len].reset_index(drop=True)

    n_after = len(df)
    print(f"[preprocess] Lignes : {n_before} -> {n_after} après nettoyage/dédoublonnage")
    print("[preprocess] Distribution des classes :")
    print(df["label"].value_counts(normalize=True))

    train_df, test_df = train_test_split(
        df[["message", "clean_message", "label"]],
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=df["label"],
    )

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"[preprocess] Train : {len(train_df)} lignes -> {train_path}")
    print(f"[preprocess] Test  : {len(test_df)} lignes -> {test_path}")


if __name__ == "__main__":
    main()
