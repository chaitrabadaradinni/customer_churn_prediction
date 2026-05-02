import streamlit as st
import pickle
import numpy as np
import pandas as pd

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")

st.title("📉 Customer Churn Prediction")

# Load model files
model = pickle.load(open('churn_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
columns = pickle.load(open('columns.pkl', 'rb'))

# -------- INPUTS --------
tenure = st.number_input("Tenure (months)", value=12)
monthly_charges = st.number_input("Monthly Charges", value=70)
total_charges = st.number_input("Total Charges", value=1000)

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
tech_support = st.selectbox("Tech Support", ["Yes", "No"])
online_security = st.selectbox("Online Security", ["Yes", "No"])

# -------- PREDICT --------
if st.button("Predict Churn"):

    input_data = pd.DataFrame(0, index=[0], columns=columns)

    input_data['tenure'] = tenure
    input_data['MonthlyCharges'] = monthly_charges
    input_data['TotalCharges'] = total_charges

    # Encoding
    if contract == "One year":
        input_data['Contract_One year'] = 1
    elif contract == "Two year":
        input_data['Contract_Two year'] = 1

    if internet == "Fiber optic":
        input_data['InternetService_Fiber optic'] = 1
    elif internet == "No":
        input_data['InternetService_No'] = 1

    input_data['TechSupport_Yes'] = 1 if tech_support == "Yes" else 0
    input_data['OnlineSecurity_Yes'] = 1 if online_security == "Yes" else 0

    # Scale
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)[0]
    prob = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Customer likely to churn ({prob*100:.2f}%)")
    else:
        st.success(f"✅ Customer likely to stay ({(1-prob)*100:.2f}%)")