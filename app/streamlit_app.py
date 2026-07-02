"""
Interface Streamlit pour la détection de tweets suspects (Partie 7 - Option A).

Usage : streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

import joblib
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocess import clean_text

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load(MODELS_DIR / "vectorizer.joblib")
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    with open(MODELS_DIR / "best_model_name.txt") as f:
        model_name = f.read().strip()
    return vectorizer, model, model_name


def predict(text: str, vectorizer, model):
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    pred = int(model.predict(X)[0])
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(X)[0, 1])
    elif hasattr(model, "decision_function"):
        score = model.decision_function(X)[0]
        proba = 1 / (1 + pow(2.718281828, -score))  # sigmoïde approx. si pas de proba native
    else:
        proba = float(pred)
    return pred, proba


def main():
    st.set_page_config(page_title="Détection de Tweets Suspects", page_icon="🐦", layout="centered")
    st.title("🐦 Détection de Tweets Suspects")
    st.caption("Examen final - Git & DVC | Modèle entraîné via le pipeline DVC du projet")

    vectorizer, model, model_name = load_artifacts()
    st.sidebar.markdown(f"**Modèle chargé :** `{model_name}`")
    st.sidebar.markdown("**Représentation :** TF-IDF")

    tweet = st.text_area("Saisissez un tweet à analyser :", height=120,
                          placeholder="Ex: I love how easy this app is to use!")

    if st.button("Analyser", type="primary") and tweet.strip():
        pred, proba = predict(tweet, vectorizer, model)

        col1, col2 = st.columns(2)
        with col1:
            if pred == 1:
                st.error("⚠️ Tweet classé : **SUSPECT**")
            else:
                st.success("✅ Tweet classé : **NORMAL**")
        with col2:
            st.metric("Probabilité 'suspect'", f"{proba:.1%}")

        st.progress(min(max(proba, 0.0), 1.0))

    elif tweet.strip() == "":
        st.info("Saisissez un tweet ci-dessus puis cliquez sur Analyser.")


if __name__ == "__main__":
    main()
