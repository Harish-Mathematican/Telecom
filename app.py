import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Telecom Churn Intelligence AI", page_icon="📡", layout="wide")

st.title("📡 Telecom Customer Churn Intelligence & Risk Scoring Engine")
st.markdown("### Production Enterprise Machine Learning & Retention Playbook Generator")

st.sidebar.header("Customer Account Profile")

tenure = st.sidebar.slider("Tenure (Months)", 1, 72, 12)
contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
monthly_charges = st.sidebar.slider("Monthly Charges ($ CAD)", 18.0, 120.0, 75.0)
payment = st.sidebar.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
tech_support = st.sidebar.selectbox("Tech Support Subscribed", ["No", "Yes", "No internet service"])
paperless = st.sidebar.selectbox("Paperless Billing", ["Yes", "No"])

# Simple risk heuristic model for interactive UI demo
risk_score = 0.15
if contract == "Month-to-month": risk_score += 0.35
if internet == "Fiber optic": risk_score += 0.20
if payment == "Electronic check": risk_score += 0.15
if tech_support == "No": risk_score += 0.10
if tenure < 12: risk_score += 0.15
if contract == "Two year": risk_score -= 0.30
if tenure > 36: risk_score -= 0.15

churn_prob = float(np.clip(risk_score, 0.03, 0.96))

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Predicted Churn Probability", f"{churn_prob*100:.1f}%")

with col2:
    if churn_prob > 0.70:
        st.error("Risk Tier: HIGH RISK (>70%)")
    elif churn_prob > 0.35:
        st.warning("Risk Tier: MEDIUM RISK (35-70%)")
    else:
        st.success("Risk Tier: LOW RISK (<35%)")

with col3:
    est_ltv = monthly_charges * 24
    st.metric("Estimated 2-Year LTV Risk", f"${est_ltv:,.2f} CAD")

st.markdown("---")
st.subheader("📋 Recommended Automated Retention Playbook")

if churn_prob > 0.70:
    st.markdown("""
    - 🔴 **Action:** Route immediately to Senior Retention Specialist.
    - 🎁 **Incentive:** Offer **10% monthly discount** for migrating to a 12-month contract.
    - 🛠️ **Service:** Bundle **3 months of free 24/7 Tech Support**.
    """)
elif churn_prob > 0.35:
    st.markdown("""
    - 🟡 **Action:** Automated mobile app / email retention nudge.
    - 🎁 **Incentive:** Offer **$10 bill credit** for switching payment method to automatic Bank Transfer or Credit Card.
    """)
else:
    st.markdown("""
    - 🟢 **Action:** Maintain standard customer success monitoring.
    - 📈 **Upsell:** Offer complementary add-on trial (Online Security / Device Protection).
    """)
