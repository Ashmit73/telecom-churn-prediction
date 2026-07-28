import sys
import os
import streamlit as st
import pandas as pd

from src.pipeline.predict_pipeline import CustomData, PredictPipeline
from src.logger import logging
from src.exception import CustomException

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Telco Churn Intelligence Platform",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main {
        padding-top: 1rem;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Header & Navigation
# ---------------------------------------------------------
st.title("📊 Enterprise Customer Churn Prediction Engine")
st.markdown("Automated Machine Learning Inference Pipeline for Real-Time Churn Assessment")
st.markdown("---")

tab1, tab2 = st.tabs(["🎯 Single Customer Inference", "📂 Batch Predictions"])

# ---------------------------------------------------------
# Tab 1: Single Customer Form Input
# ---------------------------------------------------------
with tab1:
    st.subheader("Customer Demographics & Account Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        SeniorCitizen = st.selectbox("Senior Citizen Status", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        Partner = st.selectbox("Has Partner?", ["Yes", "No"])
        Dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
        tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)

    with col2:
        PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
        MultipleLines = st.selectbox("Multiple Lines Service", ["No phone service", "No", "Yes"])
        InternetService = st.selectbox("Internet Provider", ["DSL", "Fiber optic", "No"])
        OnlineSecurity = st.selectbox("Online Security Feature", ["No", "Yes", "No internet service"])
        OnlineBackup = st.selectbox("Online Backup Storage", ["No", "Yes", "No internet service"])
        DeviceProtection = st.selectbox("Device Protection Plan", ["No", "Yes", "No internet service"])

    with col3:
        TechSupport = st.selectbox("Tech Support Priority", ["No", "Yes", "No internet service"])
        StreamingTV = st.selectbox("Streaming TV Service", ["No", "Yes", "No internet service"])
        StreamingMovies = st.selectbox("Streaming Movies Service", ["No", "Yes", "No internet service"])
        Contract = st.selectbox("Contract Terms", ["Month-to-month", "One year", "Two year"])
        PaperlessBilling = st.selectbox("Paperless Billing Option", ["Yes", "No"])
        PaymentMethod = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
        )

    st.markdown("---")
    st.subheader("Billing & Financial Metrics")

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        MonthlyCharges = st.number_input(
            "Monthly Charges ($)",
            min_value=18.0,
            max_value=150.0,
            value=65.0,
            step=0.5
        )
    with f_col2:
        # Default TotalCharges calculated logically based on tenure and monthly charges
        default_total = float(tenure * MonthlyCharges) if tenure > 0 else MonthlyCharges
        TotalCharges = st.number_input(
            "Total Charges ($)",
            min_value=18.0,
            max_value=9000.0,
            value=max(18.0, default_total),
            step=1.0
        )

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("Evaluate Churn Risk", type="primary", use_container_width=True):
        try:
            logging.info("Gathering input records from Streamlit UI")

            # 1. Map input features into CustomData Schema
            custom_data = CustomData(
                gender=gender,
                SeniorCitizen=SeniorCitizen,
                Partner=Partner,
                Dependents=Dependents,
                tenure=tenure,
                PhoneService=PhoneService,
                MultipleLines=MultipleLines,
                InternetService=InternetService,
                OnlineSecurity=OnlineSecurity,
                OnlineBackup=OnlineBackup,
                DeviceProtection=DeviceProtection,
                TechSupport=TechSupport,
                StreamingTV=StreamingTV,
                StreamingMovies=StreamingMovies,
                Contract=Contract,
                PaperlessBilling=PaperlessBilling,
                PaymentMethod=PaymentMethod,
                MonthlyCharges=MonthlyCharges,
                TotalCharges=TotalCharges
            )

            # 2. Convert mapped features to DataFrame format
            input_df = custom_data.get_data_as_data_frame()

            # 3. Trigger Production Prediction Pipeline
            predict_pipeline = PredictPipeline()
            prediction, probability = predict_pipeline.predict(input_df)

            st.markdown("### 📈 Risk Evaluation Summary")
            churn_risk_score = float(probability[0]) * 100

            if prediction[0] == 1:
                st.error(
                    f"🔴 **HIGH CHURN RISK DETECTED**\n\n"
                    f"Estimated Churn Probability: **{churn_risk_score:.2f}%**\n\n"
                    f"*Recommendation:* Flag customer for retention campaigns and offer long-term contract discounts."
                )
            else:
                st.success(
                    f"🟢 **LOW CHURN RISK (LOYAL CUSTOMER)**\n\n"
                    f"Estimated Retention Score: **{(100 - churn_risk_score):.2f}%** (Churn Risk: {churn_risk_score:.2f}%)\n\n"
                    f"*Recommendation:* Standard account tracking."
                )

        except Exception as e:
            st.error(f"Inference Engine Failed: {str(e)}")
            logging.error(f"Error during Streamlit execution: {str(e)}")

# ---------------------------------------------------------
# Tab 2: Batch CSV Upload Prediction
# ---------------------------------------------------------
with tab2:
    st.subheader("Batch Dataset Inference")
    st.info("Upload a CSV file containing customer records to execute multi-row prediction.")

    uploaded_file = st.file_uploader("Upload Raw Data CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.markdown("**Data Preview:**")
            st.dataframe(batch_df.head(5))

            if st.button("Run Batch Inference Process", type="secondary"):
                with st.spinner("Processing records..."):
                    pipeline = PredictPipeline()

                    # Ensure customerID is kept aside if present in uploaded CSV
                    if 'customerID' in batch_df.columns:
                        features_df = batch_df.drop(columns=['customerID'])
                    else:
                        features_df = batch_df.copy()

                    predictions, probabilities = pipeline.predict(features_df)

                    batch_df["Churn_Prediction"] = predictions
                    batch_df["Churn_Probability (%)"] = (probabilities * 100).round(2)

                    st.success("Batch Prediction Process Finished!")
                    st.dataframe(batch_df)

                    # Download Generated Result Option
                    csv_output = batch_df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="📥 Download Inference Results CSV",
                        data=csv_output,
                        file_name="telco_churn_predictions_output.csv",
                        mime="text/csv"
                    )

        except Exception as e:
            st.error(f"Batch Processing Exception: {str(e)}")
            logging.error(f"Error in batch inference tab: {str(e)}")