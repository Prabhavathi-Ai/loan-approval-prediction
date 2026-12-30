import streamlit as st
import pandas as pd
import joblib
import numpy as np
import shap
from pathlib import Path

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Loan Approval System",
    page_icon="🏦",
    layout="wide"
)

# ---------------- DESIGN ----------------
st.markdown("""
<style>
.stApp {
    background-color: #F3F6FA;
}
h1, h2, h3, p, label {
    color: #101D35;
}
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #DCE3ED;
    padding: 18px;
    border-radius: 12px;
}
.stButton button, .stFormSubmitButton button {
    background-color: #2878D0;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model_path = (
        Path(__file__).resolve().parent.parent
        / "models"
        / "loan_approval_model.pkl"
    )

    artifact = joblib.load(model_path)

    return artifact["model"], artifact["feature_names"]

try:
    model, feature_names = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error("Model could not be loaded. Check models/loan_approval_model.pkl.")
    st.exception(e)

# ---------------- HEADER ----------------
st.title("🏦 Loan Approval Prediction")
st.caption("AI-powered loan application assessment system")
st.divider()

# ---------------- NAVIGATION ----------------
overview, individual, bulk, insights = st.tabs([
    "📊 Overview",
    "👤 Individual Prediction",
    "📁 Bulk Testing",
    "🧠 AI Model Insights"
])

# ==================================================
# OVERVIEW
# ==================================================
with overview:
    st.header("Dashboard Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Applications", "4,269")
    c2.metric("Approved", "2,656", "62.17%")
    c3.metric("Rejected", "1,613", "37.83%")
    c4.metric("Model Accuracy", "98.36%")

    st.subheader("Application Distribution")

    chart_data = pd.DataFrame({
        "Status": ["Approved", "Rejected"],
        "Applications": [2656, 1613]
    })

    st.bar_chart(
        chart_data.set_index("Status"),
        color="#2878D0"
    )

    with st.container(border=True):
        st.subheader("About This System")
        st.write(
            "This application uses a Random Forest machine learning "
            "model to assess loan applications using applicant "
            "financial and personal information."
        )
        st.info(
            "The statistics above describe the original dataset, "
            "not live daily application activity."
        )

# ==================================================
# INDIVIDUAL PREDICTION
# ==================================================
with individual:

    st.header("Individual Loan Prediction")
    st.write("Enter the applicant's information to assess the application.")

    with st.form("loan_prediction_form"):

        st.subheader("1. Applicant Information")

        col1, col2 = st.columns(2)

        with col1:
            loan_id = st.text_input(
                "Loan Application ID",
                placeholder="Example: LA10001"
            )

            dependents = st.number_input(
                "Number of Dependents",
                min_value=0,
                max_value=10,
                value=2
            )

            education = st.selectbox(
                "Education",
                ["Graduate", "Not Graduate"]
            )

            self_employed = st.selectbox(
                "Self Employed",
                ["No", "Yes"]
            )

        with col2:
            income = st.number_input(
                "Annual Income (₹)",
                min_value=0,
                value=5000000,
                step=100000
            )

            loan_amount = st.number_input(
                "Loan Amount (₹)",
                min_value=0,
                value=2000000,
                step=100000
            )

            loan_term = st.number_input(
                "Loan Term (Years)",
                min_value=1,
                max_value=30,
                value=10
            )

            cibil_score = st.number_input(
                "CIBIL Score",
                min_value=300,
                max_value=900,
                value=750
            )

        st.divider()
        st.subheader("2. Asset Information")

        col3, col4 = st.columns(2)

        with col3:
            residential_assets = st.number_input(
                "Residential Assets (₹)",
                min_value=0,
                value=5000000,
                step=100000
            )

            commercial_assets = st.number_input(
                "Commercial Assets (₹)",
                min_value=0,
                value=2000000,
                step=100000
            )

        with col4:
            luxury_assets = st.number_input(
                "Luxury Assets (₹)",
                min_value=0,
                value=1000000,
                step=100000
            )

            bank_assets = st.number_input(
                "Bank Assets (₹)",
                min_value=0,
                value=1500000,
                step=100000
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Predict Loan Status",
            use_container_width=True
        )

    # ---------------- PREDICTION ----------------
    if submitted:

        if not model_loaded:
            st.error("The model is unavailable. Please check the model file.")

        elif not loan_id.strip():
            st.warning("Please enter a Loan Application ID.")

        else:

            # Prepare applicant input
            applicant = pd.DataFrame([{
                "no_of_dependents": dependents,
                "education": education,
                "self_employed": self_employed,
                "income_annum": income,
                "loan_amount": loan_amount,
                "loan_term": loan_term,
                "cibil_score": cibil_score,
                "residential_assets_value": residential_assets,
                "commercial_assets_value": commercial_assets,
                "luxury_assets_value": luxury_assets,
                "bank_asset_value": bank_assets
            }])

            # Apply the same encoding used during training
            applicant_encoded = pd.get_dummies(
                applicant,
                columns=["education", "self_employed"],
                drop_first=True,
                dtype=int
            )

            # Match the exact model training feature order
            applicant_encoded = applicant_encoded.reindex(
                columns=feature_names,
                fill_value=0
            )

            prediction = int(model.predict(applicant_encoded)[0])

            probability_values = model.predict_proba(
                applicant_encoded
            )[0]

            predicted_class_index = list(model.classes_).index(prediction)
            confidence = probability_values[predicted_class_index] * 100

            status = "APPROVED" if prediction == 1 else "REJECTED"

            st.divider()
            st.header("3. Prediction Result")

            with st.container(border=True):

                st.write(f"**Loan Application ID:** {loan_id}")

                if prediction == 1:
                    st.success(f"### {status}")
                else:
                    st.error(f"### {status}")

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.caption(
                    "Confidence is the model's estimated probability "
                    "for its predicted class, not a guarantee of approval."
                )

            # Applicant summary
            st.subheader("Applicant Details")

            summary = pd.DataFrame({
                "Information": [
                    "Dependents",
                    "Education",
                    "Self Employed",
                    "Annual Income",
                    "Loan Amount",
                    "Loan Term",
                    "CIBIL Score"
                ],
                "Value": [
                    dependents,
                    education,
                    self_employed,
                    f"₹{income:,.0f}",
                    f"₹{loan_amount:,.0f}",
                    f"{loan_term} years",
                    cibil_score
                ]
            })

            st.dataframe(
                summary,
                use_container_width=True,
                hide_index=True
            )

            # SHAP explanation
            st.subheader("4. Prediction Rationale")

            try:
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(applicant_encoded)

                if isinstance(shap_values, list):
                    contributions = np.asarray(
                        shap_values[predicted_class_index]
                    )[0]

                else:
                    contributions = np.asarray(shap_values)

                    if contributions.ndim == 3:
                        contributions = contributions[
                            0, :, predicted_class_index
                        ]
                    elif contributions.ndim == 2:
                        contributions = contributions[0]

                feature_labels = {
                    "no_of_dependents": "Number of Dependents",
                    "income_annum": "Annual Income",
                    "loan_amount": "Loan Amount",
                    "loan_term": "Loan Term",
                    "cibil_score": "CIBIL Score",
                    "residential_assets_value": "Residential Assets",
                    "commercial_assets_value": "Commercial Assets",
                    "luxury_assets_value": "Luxury Assets",
                    "bank_asset_value": "Bank Assets",
                    "education_Not Graduate": "Education",
                    "self_employed_Yes": "Self Employment"
                }

                explanation = pd.DataFrame({
                    "Feature": [
                        feature_labels.get(name, name)
                        for name in feature_names
                    ],
                    "Contribution": contributions
                })

                explanation["Impact"] = explanation[
                    "Contribution"
                ].apply(
                    lambda x: (
                        "Supports prediction"
                        if x > 0 else "Opposes prediction"
                    )
                )

                top_three = explanation.reindex(
                    explanation["Contribution"].abs().sort_values(
                        ascending=False
                    ).index
                ).head(3)

                for _, item in top_three.iterrows():

                    direction = item["Impact"]

                    st.markdown(
                        f"**{item['Feature']}** — {direction}"
                    )

                st.caption(
                    "These are the three strongest SHAP factors for "
                    "this prediction. They explain model behaviour, "
                    "not necessarily cause-and-effect relationships."
                )

            except Exception:
                st.warning(
                    "The prediction was generated, but the local "
                    "SHAP explanation could not be calculated. "
                    "No explanation has been fabricated."
                )

            st.info(
                "This is an AI-generated assessment for demonstration "
                "purposes. It is not an official bank sanction or rejection."
            )

# ==================================================
# BULK TESTING
# ==================================================
with bulk:
    st.header("Bulk Dataset Testing")
    st.info("CSV upload and multiple application predictions will be added next.")

# ==================================================
# AI MODEL INSIGHTS
# ==================================================
with insights:
    st.header("AI Model Insights")

    st.metric("Model Accuracy", "98.36%")

    st.write("**Algorithm:** Random Forest Classifier")
    st.write("**Number of Estimators:** 100")
    st.write("**Training Samples:** 3,415")
    st.write("**Testing Samples:** 854")

    st.info(
        "Model evaluation charts and feature importance "
        "visualizations will be added in the next stage."
    )
