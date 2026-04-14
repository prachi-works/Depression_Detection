# app.py
import streamlit as st
import pickle
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load model, vectorizer, and dataset
model = pickle.load(open("model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))
df = pd.read_csv("depression_dataset_large.csv")  # columns: text,label,advice

st.title("🧠 Depression Detection with Advice")

# Text Cleaning Function
def clean_text(t):
    t = t.lower().strip()
    return t

text = st.text_area("Enter your feelings:")

if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = clean_text(text)
        vec_input = tfidf.transform([cleaned])
        prob = model.predict_proba(vec_input)[0][1]

        threshold = 0.40  # balanced + accurate

        if prob >= threshold:
            st.error("⚠️ Depression signs detected")
            df_depressed = df[df['label'] == 1].reset_index(drop=True)

            similarities = cosine_similarity(
                vec_input,
                tfidf.transform(df_depressed['text'])
            ).flatten()

            best_idx = np.argmax(similarities)
            st.info("Advice:\n" + df_depressed.loc[best_idx, "advice"])

        else:
            st.success("😊 No depression signs detected")
            df_non_depressed = df[df['label'] == 0].reset_index(drop=True)

            similarities = cosine_similarity(
                vec_input,
                tfidf.transform(df_non_depressed['text'])
            ).flatten()

            best_idx = np.argmax(similarities)
            st.info("Advice:\n" + df_non_depressed.loc[best_idx, "advice"])
