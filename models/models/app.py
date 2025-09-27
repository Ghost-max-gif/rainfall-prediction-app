# app.py
import streamlit as st
import joblib
import numpy as np

# -------------------------------
# Load saved model
# -------------------------------
model_path = 'models/rainfall_model.pkl'
try:
    model = joblib.load(model_path)
    st.success("Model loaded successfully!")
except FileNotFoundError:
    st.error(f"Model file not found at {model_path}")
    st.stop()

# -------------------------------
# App Title
# -------------------------------
st.title("Rainfall Prediction App 🌧️")

# -------------------------------
# User Input: Month
# -------------------------------
month = st.slider("Select month (1=Jan, 12=Dec):", 1, 12, 1)

# -------------------------------
# Predict rainfall
# -------------------------------
X_pred = np.array([[month]])
predicted_rainfall = model.predict(X_pred)[0]

st.write(f"**Predicted rainfall for month {month}:** {predicted_rainfall:.2f} mm")

# -------------------------------
# Option: Predict all 12 months
# -------------------------------
if st.checkbox("Predict rainfall for all months"):
    months = np.array(range(1,13)).reshape(-1,1)
    predictions = model.predict(months)
    st.write("### Predicted rainfall for all 12 months")
    for m, rain in zip(range(1,13), predictions):
        st.write(f"Month {m}: {rain:.2f} mm")
