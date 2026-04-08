import streamlit as st
import pandas as pd
import sys
import os
import matplotlib.pyplot as plt

# =========================
# 🔧 FIX IMPORT PATH
# =========================
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_cleaning import load_data, clean_data
from src.model import train_model

# =========================
# 🎨 PAGE SETTINGS
# =========================
st.set_page_config(page_title="Mental Health Analysis", layout="centered")

# =========================
# 🎨 CUSTOM CSS
# =========================
st.markdown("""
<style>
.big-title {
    font-size:35px;
    font-weight:bold;
    text-align:center;
    color:#4CAF50;
}
.sub-title {
    text-align:center;
    font-size:18px;
    color:gray;
}
.stButton>button {
    background-color:#4CAF50;
    color:white;
    border-radius:10px;
    height:3em;
    width:100%;
}
</style>
""", unsafe_allow_html=True)

# =========================
# 🧠 TITLE
# =========================
st.markdown('<div class="big-title">🧠 Mental Health Survey Analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Mental Health Prediction System</div>', unsafe_allow_html=True)

# =========================
# 📂 LOAD DATA
# =========================
file_path = "data/survey.csv"

try:
    df = load_data(file_path)
    df = clean_data(df)
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# =========================
# 📊 DATA PREVIEW
# =========================
st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# =========================
# 🤖 TRAIN MODEL
# =========================
try:
    model, acc = train_model(df)
    st.success(f"✅ Model Accuracy: {acc:.2f}")
except Exception as e:
    st.error(f"Model training error: {e}")
    st.stop()

# =========================
# 🔍 INPUT SECTION
# =========================
st.subheader("🔍 Prediction")

age = st.slider("Select Age", 18, 60, 25)
gender = st.selectbox("Select Gender", ["Male", "Female"])
family_history = st.selectbox("Family History?", ["Yes", "No"])

# =========================
# 🔮 PREDICTION
# =========================
if st.button("Predict"):
    try:
        prediction = model.predict([[age]])

        if prediction[0] == 1:
            st.error("⚠️ Needs Mental Health Treatment")
        else:
            st.success("✅ No Treatment Needed")
    except Exception as e:
        st.error(f"Prediction error: {e}")

# =========================
# 📈 BASIC VISUALS
# =========================
st.subheader("📈 Basic Insights")

if 'Gender' in df.columns:
    st.write("Gender Distribution")
    st.bar_chart(df['Gender'].value_counts())

if 'Age' in df.columns:
    st.write("Age Trend")
    st.line_chart(df['Age'])

# =========================
# 📊 ADVANCED GRAPHS
# =========================
st.subheader("📊 Advanced Analysis")

# Age Histogram
st.write("Age Histogram")
st.bar_chart(df['Age'])

# Treatment Count
if 'treatment' in df.columns:
    st.write("Treatment Count")
    st.bar_chart(df['treatment'].value_counts())

# ✅ FIXED FAMILY HISTORY GRAPH
if 'family_history' in df.columns and 'treatment' in df.columns:
    st.write("Family History vs Treatment")

    chart_data = df.groupby('family_history')['treatment'].value_counts().unstack()
    st.bar_chart(chart_data)

# Country Distribution
if 'Country' in df.columns:
    st.write("Top Countries")
    st.bar_chart(df['Country'].value_counts().head(10))

# =========================
# 📉 MATPLOTLIB GRAPH
# =========================
st.subheader("📉 Histogram (Matplotlib)")

fig, ax = plt.subplots()
df['Age'].plot(kind='hist', ax=ax)
st.pyplot(fig)