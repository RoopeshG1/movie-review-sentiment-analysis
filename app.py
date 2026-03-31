import streamlit as st
import numpy as np
import pickle
import re
import nltk

from gensim.models import Word2Vec
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    layout="centered"
)

# -----------------------------
# Load NLTK
# -----------------------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# -----------------------------
# Load Models (cached)
# -----------------------------
@st.cache_resource
def load_all():
    model = load_model("model.h5")
    w2v_model = Word2Vec.load("word2vec.model")

    with open("word_index.pkl", "rb") as f:
        word_index = pickle.load(f)

    return model, w2v_model, word_index

model, w2v_model, word_index = load_all()

max_len = 200

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return words

# -----------------------------
# Text → Sequence
# -----------------------------
def text_to_sequence(tokens):
    return [word_index[word] for word in tokens if word in word_index]

# -----------------------------
# Prediction Function
# -----------------------------
def predict_review(text):
    tokens = preprocess(text)
    
    if len(tokens) == 0:
        return "⚠️ No valid words found", 0
    
    seq = text_to_sequence(tokens)
    padded = pad_sequences([seq], maxlen=max_len)

    pred = model.predict(padded)[0][0]

    sentiment = "Positive 😊" if pred > 0.5 else "Negative 😡"
    confidence = float(pred if pred > 0.5 else 1 - pred)

    return sentiment, confidence

# -----------------------------
# UI
# -----------------------------
st.title("🎬 Movie Review Sentiment Analysis")
st.markdown("Analyze whether a movie review is **positive or negative** using AI.")

user_input = st.text_area("✍️ Enter your movie review:", height=150)

if st.button("🔍 Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a review")
    else:
        sentiment, confidence = predict_review(user_input)

        st.success(f"🎯 Sentiment: {sentiment}")
        st.info(f"📊 Confidence: {confidence:.2f}")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("Built with ❤️ using RNN + Word2Vec + Streamlit")