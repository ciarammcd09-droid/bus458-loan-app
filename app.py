from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

CHOICES = {"Reason": ["cover_an_unexpected_cost", "credit_card_refinancing", "debt_conslidation", "home_improvement", "major_purchase", "other"], "Employment_Status": ["full_time", "part_time", "unemployed"], "Employment_Sector": ["Unknown", "communication_services", "consumer_discretionary", "consumer_staples", "energy", "financials", "health_care", "industrials", "information_technology", "materials", "real_estate", "utilities"], "Lender": ["A", "B", "C"]}


@st.cache_resource
def load_model():
    model_path = Path(__file__).with_name("my_model.pkl")
    with model_path.open("rb") as file:
        return pickle.load(file)


model = load_model()

st.title("Loan Approval Predictor")
st.write("Enter a sample application to estimate its approval probability.")

with st.form("application"):
    requested = st.number_input("Requested loan amount ($)", min_value=0, value=10000)
    fico = st.number_input("FICO score", min_value=300, max_value=850, value=680)
    income = st.number_input("Monthly gross income ($)", min_value=0, value=5000)
    housing = st.number_input("Monthly housing payment ($)", min_value=0, value=1500)
    reason = st.selectbox("Loan purpose", CHOICES["Reason"])
    status = st.selectbox("Employment status", CHOICES["Employment_Status"])
    sector = st.selectbox("Employment sector", CHOICES["Employment_Sector"])
    lender = st.selectbox("Lender", CHOICES["Lender"])
    bankrupt = st.checkbox("Previous bankruptcy or foreclosure")
    submitted = st.form_submit_button("Predict approval")

if submitted:
    # Start with the full set of model columns in their original order.
    row = pd.DataFrame(0, index=[0], columns=model.feature_names_in_)
    numeric_inputs = {
        "Requested_Loan_Amount": requested,
        "FICO_score": fico,
        "Monthly_Gross_Income": income,
        "Monthly_Housing_Payment": housing,
        "Ever_Bankrupt_or_Foreclose": int(bankrupt),
    }
    for field, value in numeric_inputs.items():
        row.loc[0, field] = value

    # Baseline categories have no dummy column, so their dummies stay at 0.
    for field, value in {
        "Reason": reason,
        "Employment_Status": status,
        "Employment_Sector": sector,
        "Lender": lender,
    }.items():
        dummy = f"{field}_{value}"
        if dummy in row.columns:
            row.loc[0, dummy] = 1

    approval_index = list(model.classes_).index(1)
    probability = model.predict_proba(row)[0, approval_index]
    prediction = "Approved" if probability >= 0.50 else "Denied"

    st.metric("Estimated approval probability", f"{probability:.1%}")
    st.write(f"Model prediction at the 0.50 cutoff: **{prediction}**")
    st.caption("BUS 458 classroom demo")
