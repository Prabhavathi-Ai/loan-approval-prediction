import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Loan Approval System",
    page_icon="🏦",
    layout="wide"
)

# Theme styling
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
    padding: 20px;
    border-radius: 12px;
}
.stButton button {
    background-color: #2878D0;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

st.title("🏦 Loan Approval Prediction")
st.caption("AI-powered loan application assessment system")
st.divider()

# Horizontal navigation
overview, individual, bulk, insights = st.tabs([
    "📊 Overview",
    "👤 Individual Prediction",
    "📁 Bulk Testing",
    "🧠 AI Model Insights"
])

# OVERVIEW
with overview:
    st.header("Dashboard Overview")
    st.write("Loan application dataset summary")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        with st.container(border=True):
            st.metric("Total Applications", "4,269")

    with c2:
        with st.container(border=True):
            st.metric("Approved", "2,656", "62.17%")

    with c3:
        with st.container(border=True):
            st.metric("Rejected", "1,613", "37.83%")

    with c4:
        with st.container(border=True):
            st.metric("Model Accuracy", "98.36%")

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
        st.subheader("About This Dashboard")
        st.write(
            "This system uses a Random Forest machine learning model "
            "to assess loan applications based on applicant information."
        )
        st.info(
            "These statistics describe the original dataset, "
            "not live daily application activity."
        )

# INDIVIDUAL PREDICTION
with individual:
    st.header("Individual Loan Prediction")
    st.info("Individual applicant prediction form will be added next.")

# BULK TESTING
with bulk:
    st.header("Bulk Dataset Testing")
    st.info("Upload a CSV file to test multiple loan applications.")

# AI INSIGHTS
with insights:
    st.header("AI Model Insights")
    st.info("Model evaluation and feature importance visualizations will be added here.")
