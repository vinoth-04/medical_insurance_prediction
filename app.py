import streamlit as st
import pickle
import numpy as np
import os

st.set_page_config(page_title="Medical Insurance Predictor", layout="centered")
st.title(" Medical Insurance Cost Predictor")
st.markdown("Predict your expected insurance cost based on health & lifestyle inputs.")

model_path = "prediction_model.pkl"

if not os.path.exists(model_path):
    st.error(" Model file not found! Please ensure 'medical_insurance_model.pkl' is in the same folder.")
    st.stop()

with open(model_path, "rb") as f:
    model = pickle.load(f)
age = st.slider("Age", 18, 100, step=1)
sex = st.selectbox("Sex", ["male", "female"])
bmi = st.number_input("BMI (Body Mass Index)", min_value=10.0, max_value=60.0, value=25.0, step=0.1)
children = st.slider("Number of Children", 0, 5)
smoker = st.selectbox("Are you a smoker?", ["yes", "no"])
region = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])

if st.button("Predict Insurance Cost"):
    sex_encoded = 1 if sex == "male" else 0
    smoker_encoded = 1 if smoker == "yes" else 0
    region_encoded = {"southeast": 0, "southwest": 1, "northeast": 2, "northwest": 3}[region]
    features = np.array([[age, sex_encoded, bmi, children, smoker_encoded, region_encoded]])
    prediction = model.predict(features)
    st.success(f"Predicted Insurance Cost: ₹{prediction[0]:,.2f}")
