import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

st.set_page_config(
    page_title="Loan Risk Prediction",
    page_icon="💰",
    layout="wide"
)

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "model/loan_ann_model.keras"
    )

    preprocessor = joblib.load(
        "model/preprocessor.pkl"
    )

    return model, preprocessor

model, preprocessor = load_model()

st.markdown("""
<style>
.stApp{
    background-color:#0E0E0E;
    color:white;
}

.gold{
    color:#FFD700;
}

div.stButton > button{
    background-color:#FFD700;
    color:black;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

st.title("💰 Loan Risk Prediction System")
st.markdown("<h4 class='gold'>ANN Powered Decision Support</h4>",
            unsafe_allow_html=True)

st.sidebar.header("Applicant Information")

age = st.sidebar.slider("Age",18,80,30)
income = st.sidebar.number_input("Income",10000,200000,50000)
loan_amount = st.sidebar.number_input("Loan Amount",1000,100000,20000)

credit_score = st.sidebar.slider("Credit Score",300,850,650)
years_exp = st.sidebar.slider("Years Experience",0,40,5)

gender = st.sidebar.selectbox(
    "Gender",
    ["Male","Female"]
)

education = st.sidebar.selectbox(
    "Education",
    ["High School","Bachelor","Master","PhD"]
)

city = st.sidebar.selectbox(
    "City",
    ["New York","Chicago","Houston","San Francisco"]
)

employment = st.sidebar.selectbox(
    "Employment Type",
    ["Employed","Self-Employed","Unemployed"]
)

if st.button("Predict Loan Approval"):

    input_df = pd.DataFrame({
        "Age":[age],
        "Income":[income],
        "LoanAmount":[loan_amount],
        "CreditScore":[credit_score],
        "YearsExperience":[years_exp],
        "Gender":[gender],
        "Education":[education],
        "City":[city],
        "EmploymentType":[employment]
    })

    transformed = preprocessor.transform(input_df)

    probability = model.predict(transformed)[0][0]

    prediction = int(probability >= 0.5)

    if prediction == 1:
        st.success("✅ Loan Likely to be Approved")
    else:
        st.error("❌ Loan Likely to be Rejected")

    st.subheader("Approval Probability")
    st.progress(float(probability))

    st.metric(
        "Confidence",
        f"{probability*100:.2f}%"
    )

    st.dataframe(input_df)