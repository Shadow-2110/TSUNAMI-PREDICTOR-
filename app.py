import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load saved files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

st.title("🌊 Tsunami Prediction App")
st.write("Enter earthquake parameters to predict whether a tsunami will occur.")

# Input Fields
magnitude = st.number_input("Magnitude", 0.0, 15.0, 5.0)
cdi = st.number_input("CDI (Community Determined Intensity)", 0.0, 15.0, 1.0)
mmi = st.number_input("MMI (Modified Mercalli Intensity)", 0.0, 10.0, 1.0)
sig = st.number_input("Significance", 0, 2000, 100)
nst = st.number_input("NST (Number of seismic stations)", 0, 1000, 10)
dmin = st.number_input("Distance to nearest station", 0.0, 10.0, 0.1)
gap = st.number_input("Gap", 0, 360, 180)
depth = st.number_input("Depth (km)", 0.0, 800.0, 10.0)
latitude = st.number_input("Latitude", -90.0, 90.0, 0.0)
longitude = st.number_input("Longitude", -180.0, 180.0, 0.0)
year = st.number_input("Year", 1900, 2100, 2020)
month = st.number_input("Month", 1, 12, 1)

# Create a dictionary for input
input_data = {
    'magnitude': magnitude,
    'cdi': cdi,
    'mmi': mmi,
    'sig': sig,
    'nst': nst,
    'dmin': dmin,
    'gap': gap,
    'depth': depth,
    'latitude': latitude,
    'longitude': longitude,
    'Year': year,
    'Month': month
}

# Convert to dataframe
input_df = pd.DataFrame([input_data])

# One-hot encode using saved column structure
input_encoded = pd.get_dummies(input_df, columns=['cdi', 'mmi'], drop_first=True)

# Add missing columns
for col in columns:
    if col not in input_encoded:
        input_encoded[col] = 0

# Reorder columns
input_encoded = input_encoded[columns]

# Scale numeric data
scaled_input = scaler.transform(input_encoded)

# Predict
if st.button("Predict Tsunami"):
    prediction = model.predict(scaled_input)[0]
    pred_prob = model.predict_proba(scaled_input)[0][1]

    if prediction == 1:
        st.error(f"⚠ Tsunami Likely — Probability: {pred_prob:.2f}")
    else:
        st.success(f"✅ No Tsunami Likely — Probability: {pred_prob:.2f}")
