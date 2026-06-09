import streamlit as st
import numpy as np
import joblib

# ---------------------- LOAD FILES ----------------------

model = joblib.load('rf_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoders = joblib.load('label_encoders.pkl')
target_encoder = joblib.load('target_encoder.pkl')

# ---------------------- PAGE SETTINGS ----------------------

st.set_page_config(
    page_title='Dry Eye Prediction',
    layout='centered'
)

st.title('👁 Dry Eye Disease Prediction')
st.write('Enter patient details:')

# ---------------------- INPUTS ----------------------

# Gender
gender_label = st.selectbox(
    'Gender',
    ['Male', 'Female']
)

# Convert Male/Female → M/F
gender = 'M' if gender_label == 'Male' else 'F'

# Encode gender
gender_encoded = label_encoders['Gender'].transform([gender])[0]

# ---------------------- NUMERIC INPUTS ----------------------

age = st.number_input(
    'Age',
    min_value=1,
    max_value=100,
    value=30
)

sleep_duration = st.number_input(
    'Sleep duration (hours)',
    min_value=0.0,
    max_value=24.0,
    value=7.0
)

sleep_quality = st.slider(
    'Sleep quality (1-5)',
    1, 5, 3
)

stress_level = st.slider(
    'Stress level (1-5)',
    1, 5, 3
)

heart_rate = st.number_input(
    'Heart rate',
    min_value=40,
    max_value=200,
    value=70
)

daily_steps = st.number_input(
    'Daily steps',
    min_value=0,
    max_value=50000,
    value=5000
)

physical_activity = st.number_input(
    'Physical activity (mins/day)',
    min_value=0,
    max_value=300,
    value=30
)

height = st.number_input(
    'Height (cm)',
    min_value=100,
    max_value=220,
    value=165
)

weight = st.number_input(
    'Weight (kg)',
    min_value=30,
    max_value=200,
    value=65
)

avg_screen_time = st.number_input(
    'Average screen time (hours)',
    min_value=0.0,
    max_value=24.0,
    value=6.0
)

# ---------------------- YES / NO INPUTS ----------------------

def yn(val):
    return 1 if val == 'Yes' else 0

sleep_disorder = yn(
    st.selectbox('Sleep disorder', ['Yes', 'No'])
)

wake_night = yn(
    st.selectbox('Wake up during night', ['Yes', 'No'])
)

sleep_day = yn(
    st.selectbox('Feel sleepy during day', ['Yes', 'No'])
)

caffeine = yn(
    st.selectbox('Caffeine consumption', ['Yes', 'No'])
)

alcohol = yn(
    st.selectbox('Alcohol consumption', ['Yes', 'No'])
)

smoking = yn(
    st.selectbox('Smoking', ['Yes', 'No'])
)

medical_issue = yn(
    st.selectbox('Medical issue', ['Yes', 'No'])
)

ongoing_med = yn(
    st.selectbox('Ongoing medication', ['Yes', 'No'])
)

smart_device = yn(
    st.selectbox('Smart device before bed', ['Yes', 'No'])
)

blue_light = yn(
    st.selectbox('Blue-light filter', ['Yes', 'No'])
)

eye_strain = yn(
    st.selectbox('Discomfort / Eye strain', ['Yes', 'No'])
)

redness = yn(
    st.selectbox('Redness in eye', ['Yes', 'No'])
)

itchiness = yn(
    st.selectbox('Itchiness / Irritation in eye', ['Yes', 'No'])
)

# ---------------------- PREDICTION ----------------------

if st.button('🔍 Predict'):

    # Final input order
    input_data = [
        gender_encoded,
        age,
        sleep_duration,
        sleep_quality,
        stress_level,
        heart_rate,
        daily_steps,
        physical_activity,
        height,
        weight,
        sleep_disorder,
        wake_night,
        sleep_day,
        caffeine,
        alcohol,
        smoking,
        medical_issue,
        ongoing_med,
        smart_device,
        avg_screen_time,
        blue_light,
        eye_strain,
        redness,
        itchiness
    ]

    # Convert to array
    input_array = np.array(input_data).reshape(1, -1)

    # Scale input
    input_scaled = scaler.transform(input_array)

    # Predict
    prediction = model.predict(input_scaled)[0]

    # Decode prediction
    result = target_encoder.inverse_transform([prediction])[0]

    # Show result
    if result in ['Yes', 'Y', 1]:
        st.error('⚠️ Dry Eye Disease Detected')
    else:
        st.success('✅ No Dry Eye Disease Detected')