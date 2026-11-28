import streamlit as st
import joblib
import numpy as np
import pandas as pd

st.set_page_config(page_title="Prediksi Risiko Diabetes", page_icon="🩺")

@st.cache_resource
def load_model():
    return joblib.load("model_terbaik.pkl")

model = load_model()

st.title("🩺 Prediksi Risiko Diabetes")
st.write("Masukkan data pasien di bawah ini, lalu klik **Prediksi**. "
         "Model dilatih dari dataset Pima Indians Diabetes (Kaggle).")

col1, col2 = st.columns(2)
with col1:
    pregnancies = st.number_input("Jumlah kehamilan", 0, 20, 1)
    glucose = st.number_input("Glukosa (mg/dL)", 40, 300, 120)
    bp = st.number_input("Tekanan darah diastolik (mm Hg)", 30, 140, 70)
    skin = st.number_input("Ketebalan lipatan kulit (mm)", 5, 100, 20)
with col2:
    insulin = st.number_input("Insulin (mu U/ml)", 10, 900, 80)
    bmi = st.number_input("BMI", 10.0, 70.0, 28.0, step=0.1)
    dpf = st.number_input("Diabetes Pedigree Function", 0.05, 2.5, 0.50, step=0.01)
    age = st.number_input("Usia (tahun)", 18, 100, 33)

if st.button("Prediksi"):
    kolom = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
             "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
    data = pd.DataFrame([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]],
                        columns=kolom)
    pred = model.predict(data)[0]
    proba = model.predict_proba(data)[0][1]

    if pred == 1:
        st.error(f"Risiko TINGGI diabetes (probabilitas: {proba:.1%})")
    else:
        st.success(f"Risiko RENDAH diabetes (probabilitas: {proba:.1%})")
    st.progress(float(proba))
    st.caption("⚠️ Aplikasi ini hanya untuk tujuan pembelajaran, bukan pengganti diagnosis dokter.")
