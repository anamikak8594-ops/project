import streamlit as st
import numpy as np
import joblib

# -------------------- Load Saved Files --------------------

model = joblib.load("AB_model.pkl")     # your best model
scaler = joblib.load("scaler.pkl")
label_encoders = joblib.load("label_encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")

# -------------------- Page Settings --------------------

st.set_page_config(page_title="Medical Diagnosis Prediction", layout="centered")

st.title("Medical Diagnosis Prediction App")
st.write("Enter Patient Details")

# -------------------- USER INPUT --------------------

age = st.number_input("Age", 0, 120, 30)

bp = st.number_input("Blood Pressure", 50, 200, 120)

chol = st.number_input("Cholesterol", 100, 400, 200)

hr = st.number_input("Heart Rate", 40, 200, 80)

glucose = st.number_input("Glucose Level", 50, 300, 100)

bmi = st.number_input("BMI", 10.0, 50.0, 25.0)

# Gender
gender_label = st.selectbox(
    "Gender",
    label_encoders["Gender"].classes_
)

gender_encoded = label_encoders["Gender"].transform([gender_label])[0]

# Smoking Status
smoke_label = st.selectbox(
    "Smoking Status",
    label_encoders["Smoking_Status"].classes_
)

smoke_encoded = label_encoders["Smoking_Status"].transform([smoke_label])[0]

# -------------------- Prediction --------------------

if st.button("Predict Diagnosis"):

    input_data = np.array([[
        age,
        bp,
        chol,
        hr,
        glucose,
        bmi,
        gender_encoded,
        smoke_encoded
    ]])

    # scaling
    input_scaled = scaler.transform(input_data)

    # prediction
    prediction = model.predict(input_scaled)

    result = target_encoder.inverse_transform(prediction)

    st.success(f"Predicted Diagnosis: {result[0]}")
    