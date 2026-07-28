import os

import requests
import streamlit as st

# points at the FastAPI service - overridable via env var so docker-compose
# can point it at the service name ("api") instead of localhost
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Telecom Churn Predictor", page_icon="📉", layout="centered")

st.title("📉 Telecom Churn Predictor")
st.caption("Enter a customer's profile to estimate their churn risk.")

# --- API health check, shown quietly at the top so a down backend is
# obvious immediately instead of a confusing error after filling the form
try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    if not health.get("model_loaded"):
        st.warning("API is up but no production model is loaded yet. Train and promote a model first.")
except requests.exceptions.RequestException:
    st.error(f"Can't reach the API at {API_URL}. Is it running? (`uvicorn api.main:app --reload`)")
    st.stop()

with st.form("customer_form"):
    st.subheader("Customer Profile")

    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
        partner = st.selectbox("Has Partner", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 100, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )

    with col2:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=70.0, step=1.0)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=840.0, step=10.0)

    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

if submitted:
    payload = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }

    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()

        st.divider()
        st.subheader("Prediction")

        risk_colors = {"high": "🔴", "medium": "🟠", "low": "🟢"}
        risk = result["risk_level"]

        c1, c2, c3 = st.columns(3)
        c1.metric("Will Churn?", "Yes" if result["churn_prediction"] else "No")
        c2.metric("Churn Probability", f"{result['churn_probability']:.1%}")
        c3.metric("Risk Level", f"{risk_colors.get(risk, '')} {risk.title()}")

        st.progress(result["churn_probability"])

        if risk == "high":
            st.error("This customer is at high risk of churning. Consider a retention offer.")
        elif risk == "medium":
            st.warning("Moderate churn risk - worth monitoring.")
        else:
            st.success("Low churn risk.")

    except requests.exceptions.HTTPError:
        st.error(f"API rejected the request: {response.text}")
    except requests.exceptions.RequestException as e:
        st.error(f"Couldn't reach the API: {e}")
