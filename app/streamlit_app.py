import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Credit Risk Predictor", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("models/xgb_model.pkl")

model = load_model()

st.title("💳 Credit Default Risk Predictor")
st.markdown("Enter applicant details to predict default probability and explain the decision.")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 80, 35)
    income = st.number_input("Monthly Income (USD)", 0, 50000, 5000)
    debt_ratio = st.slider("Debt-to-Income Ratio", 0.0, 2.0, 0.3)
    util = st.slider("Credit Utilization", 0.0, 1.5, 0.4)

with col2:
    late_30 = st.number_input("Late payments (30–59 days)", 0, 10, 0)
    late_60 = st.number_input("Late payments (60–89 days)", 0, 10, 0)
    late_90 = st.number_input("Late payments (90+ days)", 0, 10, 0)
    open_loans = st.number_input("Open credit lines", 0, 30, 5)
    real_estate = st.number_input("Real estate loans", 0, 10, 1)
    dependents = st.number_input("Number of dependents", 0, 10, 1)

if st.button("Predict Risk"):
    util_bucket = 0 if util <= 0.3 else (1 if util <= 0.7 else (2 if util <= 1.0 else 3))

    input_df = pd.DataFrame([{
        "RevolvingUtilizationOfUnsecuredLines": util,
        "age": age,
        "NumberOfTime30-59DaysPastDueNotWorse": late_30,
        "DebtRatio": debt_ratio,
        "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": open_loans,
        "NumberOfTimes90DaysLate": late_90,
        "NumberRealEstateLoansOrLines": real_estate,
        "NumberOfTime60-89DaysPastDueNotWorse": late_60,
        "NumberOfDependents": dependents,
        "debt_ratio_income": debt_ratio * income,
        "util_bucket": float(util_bucket)
    }])

    prob = model.predict_proba(input_df)[0][1]

    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Default Probability", f"{prob:.1%}")
    with col_b:
        if prob > 0.5:
            st.error("🔴 HIGH RISK — Likely to default")
        elif prob > 0.3:
            st.warning("🟡 MEDIUM RISK — Monitor closely")
        else:
            st.success("🟢 LOW RISK — Creditworthy")

    st.markdown("### Why this prediction?")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)
    fig, ax = plt.subplots(figsize=(8, 4))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=input_df.iloc[0],
            feature_names=input_df.columns.tolist()
        ), show=False
    )
    st.pyplot(fig)