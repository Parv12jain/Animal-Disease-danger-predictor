import streamlit as st
import pickle
import numpy as np
import pandas as pd

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Animal Disease Risk Predictor",
    page_icon="🐾",
    layout="wide"
)

# -------------------- LOAD MODEL --------------------
@st.cache_resource
def load_model():
    with open("model_adaboost.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
}
.main {
    background-color: #0e1117;
}
.title {
    font-size: 45px;
    font-weight: 800;
    color: #4CAF50;
}
.subtitle {
    font-size: 18px;
    color: #cccccc;
}
.card {
    background: #161b22;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 0px 20px rgba(0,0,0,0.3);
}
.result-safe {
    color: #00e676;
    font-size: 32px;
    font-weight: bold;
}
.result-risk {
    color: #ff5252;
    font-size: 32px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# -------------------- HEADER --------------------
st.markdown("<div class='title'>🐾 Animal Disease Risk Predictor</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>AI-powered disease risk analysis using AdaBoost</div>", unsafe_allow_html=True)
st.write("")

# -------------------- INPUT FORM --------------------
with st.container():
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("🔍 Animal Health Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        species = st.selectbox("Species", ["Cattle", "Goat", "Sheep", "Poultry"])
        age_group = st.selectbox("Age Group", ["Young", "Adult", "Old"])

    with col2:
        symptoms = st.selectbox("Symptoms Severity", ["Low", "Medium", "High"])
        vaccination = st.selectbox("Vaccination Status", ["Yes", "No"])

    with col3:
        environment = st.selectbox("Environment", ["Clean", "Moderate", "Poor"])
        feeding = st.selectbox("Feeding Quality", ["Good", "Average", "Poor"])

    st.write("")
    predict_btn = st.button("🚨 Predict Disease Risk")

    st.markdown("</div>", unsafe_allow_html=True)

# -------------------- ENCODING (MATCH TRAINING!) --------------------
def encode_inputs():
    mapping = {
        "Cattle": 0, "Goat": 1, "Sheep": 2, "Poultry": 3,
        "Young": 0, "Adult": 1, "Old": 2,
        "Low": 0, "Medium": 1, "High": 2,
        "Yes": 1, "No": 0,
        "Clean": 0, "Moderate": 1, "Poor": 2,
        "Good": 0, "Average": 1, "Poor": 2
    }

    return np.array([[ 
        mapping[species],
        mapping[age_group],
        mapping[symptoms],
        mapping[vaccination],
        mapping[environment],
        mapping[feeding]
    ]])

# -------------------- PREDICTION --------------------
if predict_btn:
    input_data = encode_inputs()
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data).max()

    st.write("")
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("📊 Prediction Result")

    if prediction == 0:
        st.markdown("<div class='result-safe'>🟢 LOW RISK</div>", unsafe_allow_html=True)
    elif prediction == 1:
        st.markdown("<div class='result-risk'>🟠 MEDIUM RISK</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='result-risk'>🔴 HIGH RISK</div>", unsafe_allow_html=True)

    st.write(f"**Confidence:** {round(proba*100, 2)}%")
    st.markdown("</div>", unsafe_allow_html=True)

# -------------------- FOOTER --------------------
st.write("")
st.markdown("""
---
💡 *This model is for decision support only. Always consult a veterinarian.*
""")
