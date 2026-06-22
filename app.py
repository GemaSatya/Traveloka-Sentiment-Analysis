import os
import re
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ======================
# CONFIG
# ======================
st.set_page_config(
    page_title="Traveloka Sentiment Dashboard",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_terbaik_traveloka_svm.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data_traveloka_fix.csv")

# ======================
# LOAD MODEL
# ======================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# ======================
# CLEAN TEXT
# ======================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ======================
# LOAD DATASET
# ======================
df = pd.read_csv(DATA_PATH, sep="|")
df["clean_text"] = df["tweet"].apply(clean_text)

# ======================
# HEADER (HERO SECTION)
# ======================
st.title("📊 Traveloka Sentiment Analysis Dashboard")
st.caption("TF-IDF + SVM | Machine Learning Text Classification Project")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Data", len(df))
col2.metric("Positive", (df["label"] == "positive").sum())
col3.metric("Negative", (df["label"] == "negative").sum())
col4.metric("Model", "SVM + TF-IDF")

st.markdown("---")

# ======================
# SIDEBAR
# ======================
menu = st.sidebar.radio(
    "Navigation",
    ["Overview", "Dataset Insight", "Model Evaluation", "Try Prediction"]
)

# ======================
# OVERVIEW
# ======================
if menu == "Overview":
    st.subheader("📌 Project Overview")

    st.info("""
    Model ini menggunakan Support Vector Machine (SVM) dengan fitur TF-IDF untuk
    melakukan klasifikasi sentimen tweet pengguna terhadap aplikasi Traveloka.
    """)

    st.markdown("### 📂 Dataset Source")
    st.write("Dataset: Twitter Traveloka Sentiment (Kaggle)")
    st.link_button("Open Kaggle Dataset", "https://www.kaggle.com")

    st.markdown("### 📊 Sentiment Distribution")

    fig, ax = plt.subplots()
    df["label"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=ax)
    ax.set_ylabel("")
    st.pyplot(fig)

    st.success("Model Accuracy dari eksperimen: ± 85%")

# ======================
# DATASET INSIGHT
# ======================
elif menu == "Dataset Insight":
    st.subheader("📂 Dataset Preview")

    st.dataframe(df.head(15), use_container_width=True)

    st.markdown("### 🔍 Text Comparison")

    st.dataframe(df[["tweet", "clean_text"]].head(10), use_container_width=True)

# ======================
# MODEL EVALUATION
# ======================
elif menu == "Model Evaluation":
    st.subheader("🤖 Model Testing")

    if st.button("Run Evaluation"):
        X = df["clean_text"]
        y = df["label"]

        pred = model.predict(X)

        acc = (pred == y).mean()

        st.metric("Accuracy", f"{acc*100:.2f}%")

        st.markdown("### Sample Predictions")
        result = df.copy()
        result["prediction"] = pred
        result["correct"] = result["label"] == result["prediction"]

        st.dataframe(result.head(20), use_container_width=True)

# ======================
# PREDICT
# ======================
elif menu == "Try Prediction":
    st.subheader("✍️ Try Your Own Text")

    text = st.text_area("Enter text:")

    if st.button("Predict"):
        cleaned = clean_text(text)
        result = model.predict([cleaned])[0]

        if result == "positive":
            st.success("😊 Positive Sentiment")
        else:
            st.error("😞 Negative Sentiment")

        with st.expander("Details"):
            st.write("Original:", text)
            st.write("Cleaned:", cleaned)