
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap

from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Loan Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "loan_approval_model.pkl"

DATA_PATHS = [
    BASE_DIR / "data" / "processed" / "loan_approval_cleaned.csv",
    BASE_DIR / "data" / "raw" / "loan_approval_dataset.csv"
]

# =====================================================
# 2. CUSTOM CSS - WHITE AND ORANGE THEME
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #FFFFFF;
    color: #242424;
}

header[data-testid="stHeader"] {
    background-color: #FFFFFF;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #242424;
    font-weight: 650;
}

p, label {
    color: #454545;
}

.stButton > button {
    background-color: #F28C28;
    color: #FFFFFF;
    border: none;
    border-radius: 9px;
    min-height: 43px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #DB7515;
    color: #FFFFFF;
}

.stButton > button:focus {
    color: #FFFFFF;
    border: 1px solid #F28C28;
}

div[data-testid="stMetric"] {
    background: #F8F9FB;
    border: 1px solid #EAEAEA;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #242424;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #F28C28;
    border-bottom: 3px solid #F28C28;
}

div[data-testid="stTabs"] button {
    font-weight: 600;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 12px;
}

input, textarea {
    border-radius: 8px !important;
}

.orange-label {
    color: #F28C28;
    font-weight: 600;
}

.small-caption {
    color: #777777;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL AND DATASET
# =====================================================

@st.cache_resource
def load_model():

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]
    feature_names = artifact["feature_names"]

    return model, feature_names


@st.cache_data
def load_dataset():

    for path in DATA_PATHS:

        if path.exists():

            df = pd.read_csv(path)

            df.columns = df.columns.str.strip()

            if "loan_id" not in df.columns:
                raise ValueError("Dataset must contain loan_id.")

            df["loan_id"] = df["loan_id"].apply(
                lambda x: str(int(float(x)))
                if pd.notna(x) and str(x).replace(".", "", 1).isdigit()
                else str(x).strip()
            )

            for col in ["education", "self_employed", "loan_status"]:
                if col in df.columns:
                    df[col] = df[col].astype(str).str.strip()

            return df

    raise FileNotFoundError(
        "Dataset not found. Upload the cleaned CSV to data/processed/."
    )


model = None
feature_names = None
dataset = None

try:
    model, feature_names = load_model()
    dataset = load_dataset()
    app_ready = True

except Exception as e:
    app_ready = False

    st.error(
        "The model or dataset could not be loaded. "
        "Please check the repository files and dependency versions."
    )

    st.code(str(e))


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def prepare_features(raw_data):

    data = raw_data.copy()

    data.columns = data.columns.str.strip()

    data = data.drop(
        columns=["loan_id", "loan_status"],
        errors="ignore"
    )

    for col in ["education", "self_employed"]:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip()

    encoded = pd.get_dummies(
        data,
        columns=["education", "self_employed"],
        drop_first=True,
        dtype=int
    )

    encoded = encoded.reindex(
        columns=feature_names,
        fill_value=0
    )

    return encoded


def get_prediction(raw_data):

    prepared = prepare_features(raw_data)

    prediction = int(model.predict(prepared)[0])

    probabilities = model.predict_proba(prepared)[0]

    class_index = list(model.classes_).index(prediction)

    confidence = probabilities[class_index] * 100

    return prediction, confidence, prepared


def get_rationale(prepared, prediction):

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(prepared)

    class_index = list(model.classes_).index(prediction)

    if isinstance(shap_values, list):

        contributions = np.asarray(
            shap_values[class_index]
        )[0]

    else:

        contributions = np.asarray(shap_values)

        if contributions.ndim == 3:
            contributions = contributions[0, :, class_index]

        elif contributions.ndim == 2:
            contributions = contributions[0]

    # Convert contribution direction to the predicted class.
    # Positive means support for the predicted class.
    if prediction == 0:
        contributions = -contributions

    labels = {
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

    result = pd.DataFrame({
        "Feature": [
            labels.get(name, name.replace("_", " ").title())
            for name in feature_names
        ],
        "Contribution": contributions
    })

    result = result.reindex(
        result["Contribution"].abs().sort_values(
            ascending=False
        ).index
    )

    return result.head(3)


def display_applicant(record):

    details = [
        ("Dependents", "no_of_dependents", "number"),
        ("Education", "education", "text"),
        ("Employment", "self_employed", "text"),
        ("Annual Income", "income_annum", "money"),
        ("Loan Amount", "loan_amount", "money"),
        ("Loan Term", "loan_term", "years"),
        ("CIBIL Score", "cibil_score", "number"),
        ("Residential Assets", "residential_assets_value", "money"),
        ("Commercial Assets", "commercial_assets_value", "money"),
        ("Luxury Assets", "luxury_assets_value", "money"),
        ("Bank Assets", "bank_asset_value", "money")
    ]

    columns = st.columns(3)

    for index, (label, key, value_type) in enumerate(details):

        value = record[key]

        if value_type == "money":
            display_value = f"₹{float(value):,.0f}"

        elif value_type == "years":
            display_value = f"{value} years"

        else:
            display_value = str(value)

        with columns[index % 3]:

            with st.container(border=True):

                st.caption(label)

                st.markdown(f"### {display_value}")


def display_prediction(prediction, confidence, prepared):

    st.subheader("AI Prediction")

    with st.container(border=True):

        col1, col2 = st.columns([2, 1])

        with col1:

            if prediction == 1:
                st.success("## APPROVED")
                st.caption("The model predicts approval.")

            else:
                st.error("## REJECTED")
                st.caption("The model predicts rejection.")

        with col2:

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

    st.subheader("Prediction Rationale")

    try:

        rationale = get_rationale(prepared, prediction)

        for _, row in rationale.iterrows():

            with st.container(border=True):

                col1, col2 = st.columns([2, 1])

                with col1:
                    st.markdown(f"**{row['Feature']}**")

                with col2:

                    if row["Contribution"] > 0:
                        st.success("Supports prediction")

                    else:
                        st.warning("Opposes prediction")

        st.caption(
            "These are the three strongest SHAP factors for this "
            "prediction. They explain model behaviour, not causation."
        )

    except Exception:

        st.warning(
            "The prediction is available, but its SHAP explanation "
            "could not be calculated."
        )

    st.info(
        "This is an AI-generated assessment, not an official bank decision."
    )


# =====================================================
# 5. HEADER
# =====================================================

st.markdown(
    "<p class='orange-label'>LOAN MANAGEMENT PLATFORM</p>",
    unsafe_allow_html=True
)

col1, col2 = st.columns([4, 1])

with col1:
    st.title("Loan Intelligence")
    st.caption(
        "Smart loan application assessment powered by machine learning."
    )

with col2:
    st.markdown("### 🏦")

st.divider()


# =====================================================
# 6. NAVIGATION
# =====================================================

overview, individual, bulk, insights = st.tabs([
    "📊 Overview",
    "🔍 Application Lookup",
    "📁 Bulk Testing",
    "🧠 AI Insights"
])


# =====================================================
# 7. OVERVIEW
# =====================================================

with overview:

    st.title("Dashboard Overview")

    if app_ready:

        total = len(dataset)

        approved = (
            dataset["loan_status"].str.casefold() == "approved"
        ).sum()

        rejected = (
            dataset["loan_status"].str.casefold() == "rejected"
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Applications", f"{total:,}")
        col2.metric("Approved", f"{approved:,}")
        col3.metric("Rejected", f"{rejected:,}")
        col4.metric("Model Accuracy", "98.36%")

        st.divider()

        left, right = st.columns(2)

        with left:

            with st.container(border=True):

                st.subheader("Application Distribution")

                chart = pd.DataFrame({
                    "Status": ["Approved", "Rejected"],
                    "Applications": [approved, rejected]
                })

                st.bar_chart(
                    chart.set_index("Status"),
                    color="#F28C28"
                )

        with right:

            with st.container(border=True):

                st.subheader("Application Summary")

                st.write("**Approval Rate**")

                approval_rate = (
                    approved / total * 100 if total else 0
                )

                st.metric(
                    "Approved Applications",
                    f"{approval_rate:.2f}%"
                )

                st.write("**Rejection Rate**")

                rejection_rate = (
                    rejected / total * 100 if total else 0
                )

                st.metric(
                    "Rejected Applications",
                    f"{rejection_rate:.2f}%"
                )

        st.divider()

        st.subheader("Recent Applications")

        recent = dataset.tail(10).copy()

        display_columns = [
            col for col in [
                "loan_id",
                "no_of_dependents",
                "education",
                "income_annum",
                "loan_amount",
                "loan_status"
            ]
            if col in recent.columns
        ]

        st.dataframe(
            recent[display_columns].sort_index(ascending=False),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Statistics are based on the historical dataset, "
            "not live daily application activity."
        )

    else:

        st.warning("Dashboard data is unavailable.")


# =====================================================
# 8. INDIVIDUAL APPLICATION LOOKUP
# =====================================================

with individual:

    st.title("Application Lookup")

    st.caption(
        "Enter an existing Loan Application ID to retrieve "
        "applicant information and generate an AI assessment."
    )

    if app_ready:

        with st.container(border=True):

            st.subheader("Find Application")

            col1, col2 = st.columns([3, 1])

            with col1:

                loan_id = st.text_input(
                    "Loan Application ID",
                    placeholder="Enter Loan ID...",
                    key="lookup_id"
                )

            with col2:

                st.write("")

                search_clicked = st.button(
                    "🔍 Search Application",
                    use_container_width=True
                )

        if search_clicked:

            if not loan_id.strip():

                st.warning("Please enter a Loan Application ID.")

                st.session_state.pop("selected_applicant", None)

            else:

                search_value = loan_id.strip()

                matched = dataset[
                    dataset["loan_id"].str.casefold()
                    == search_value.casefold()
                ]

                if matched.empty:

                    st.error(
                        "No application found with this Loan ID."
                    )

                    st.session_state.pop(
                        "selected_applicant", None
                    )

                else:

                    st.session_state.selected_applicant = (
                        matched.iloc[[0]].copy()
                    )

        if "selected_applicant" in st.session_state:

            applicant = st.session_state.selected_applicant

            st.divider()

            st.subheader("Applicant Profile")

            st.markdown(
                f"**Application ID:** {applicant.iloc[0]['loan_id']}"
            )

            st.success("Application record retrieved successfully.")

            display_applicant(applicant.iloc[0])

            st.divider()

            try:

                prediction, confidence, prepared = get_prediction(
                    applicant
                )

                display_prediction(
                    prediction,
                    confidence,
                    prepared
                )

            except Exception as e:

                st.error("Prediction could not be generated.")

                st.caption(str(e))

            # Show original dataset outcome separately
            if "loan_status" in applicant.columns:

                st.divider()

                st.caption(
                    "Original recorded dataset outcome: "
                    + str(applicant.iloc[0]["loan_status"])
                )

    else:

        st.warning("Model and dataset must be loaded first.")


# =====================================================
# 9. BULK DATASET TESTING
# =====================================================

with bulk:

    st.title("Bulk Dataset Testing")

    st.caption(
        "Upload a CSV file to generate predictions for multiple applications."
    )

    if app_ready:

        uploaded_file = st.file_uploader(
            "Upload application CSV",
            type=["csv"]
        )

        if uploaded_file is not None:

            try:

                bulk_data = pd.read_csv(uploaded_file)

                bulk_data.columns = bulk_data.columns.str.strip()

                required_columns = [
                    "no_of_dependents",
                    "education",
                    "self_employed",
                    "income_annum",
                    "loan_amount",
                    "loan_term",
                    "cibil_score",
                    "residential_assets_value",
                    "commercial_assets_value",
                    "luxury_assets_value",
                    "bank_asset_value"
                ]

                missing = [
                    col for col in required_columns
                    if col not in bulk_data.columns
                ]

                if missing:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing)
                    )

                else:

                    if st.button(
                        "Generate Bulk Predictions",
                        use_container_width=True
                    ):

                        prepared = prepare_features(bulk_data)

                        predictions = model.predict(prepared)

                        probabilities = model.predict_proba(prepared)

                        classes = list(model.classes_)

                        results = bulk_data.copy()

                        results["Predicted Status"] = [
                            "APPROVED" if int(p) == 1 else "REJECTED"
                            for p in predictions
                        ]

                        results["Confidence"] = [
                            round(
                                probabilities[i][
                                    classes.index(predictions[i])
                                ] * 100,
                                2
                            )
                            for i in range(len(predictions))
                        ]

                        st.session_state.bulk_results = results

                        st.success(
                            f"Successfully processed {len(results)} applications."
                        )

            except Exception as e:

                st.error("Unable to process the uploaded CSV.")

                st.caption(str(e))

        if "bulk_results" in st.session_state:

            results = st.session_state.bulk_results

            st.subheader("Prediction Results")

            approved_count = (
                results["Predicted Status"] == "APPROVED"
            ).sum()

            rejected_count = (
                results["Predicted Status"] == "REJECTED"
            ).sum()

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Tested", len(results))
            col2.metric("Predicted Approved", approved_count)
            col3.metric("Predicted Rejected", rejected_count)

            display_cols = [
                col for col in [
                    "loan_id",
                    "Predicted Status",
                    "Confidence"
                ]
                if col in results.columns
            ]

            st.dataframe(
                results[display_cols],
                use_container_width=True,
                hide_index=True
            )

            csv_data = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Prediction Results",
                data=csv_data,
                file_name="loan_prediction_results.csv",
                mime="text/csv"
            )

    else:

        st.warning("Model and dataset must be loaded first.")


# =====================================================
# 10. AI MODEL INSIGHTS
# =====================================================

with insights:

    st.title("AI Model Insights")

    if app_ready:

        col1, col2, col3 = st.columns(3)

        col1.metric("Algorithm", "Random Forest")
        col2.metric("Model Accuracy", "98.36%")
        col3.metric("Decision Trees", "100")

        st.divider()

        st.subheader("Model Information")

        with st.container(border=True):

            st.write("**Algorithm:** Random Forest Classifier")
            st.write("**Training Samples:** 3,415")
            st.write("**Testing Samples:** 854")
            st.write("**Input Features:** 11")
            st.write("**Number of Estimators:** 100")

        st.divider()

        st.subheader("Feature Importance")

        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": model.feature_importances_
        })

        importance = importance.sort_values(
            "Importance",
            ascending=False
        )

        importance["Feature"] = importance["Feature"].str.replace(
            "_", " ", regex=False
        ).str.title()

        st.bar_chart(
            importance.set_index("Feature"),
            color="#F28C28"
        )

        st.caption(
            "Feature importance indicates how much features "
            "contributed to the Random Forest model's decisions overall. "
            "It does not establish causation."
        )

    else:

        st.warning("Model insights are unavailable.")


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#888888; padding:10px;">
        Loan Intelligence Platform | Random Forest Machine Learning
        <br>
        AI-generated predictions are for assessment purposes only.
    </div>
    """,
    unsafe_allow_html=True
)
