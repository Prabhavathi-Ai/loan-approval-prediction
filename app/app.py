
import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

# Dashboard heading
st.title("🏦 Loan Approval Prediction System")
st.caption("AI-powered loan application assessment")
st.divider()

# Navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Overview",
        "Individual Prediction",
        "Bulk Dataset Testing",
        "AI Model Insights"
    ]
)

if page == "Overview":

    st.header("Dashboard Overview")

    # Historical dataset statistics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Applications", "4,269")
    col2.metric("Approved", "2,656")
    col3.metric("Rejected", "1,613")
    col4.metric("Model Accuracy", "98.36%")

    st.divider()

    st.subheader("Application Summary")

    chart_data = pd.DataFrame({
        "Status": ["Approved", "Rejected"],
        "Applications": [2656, 1613]
    })

    st.bar_chart(
        chart_data.set_index("Status")
    )

    st.info(
        "The figures above represent the historical training dataset. "
        "Today's new predictions will be tracked separately."
    )

elif page == "Individual Prediction":
    st.header("Individual Loan Prediction")
    st.info("Loan application form will appear here.")

elif page == "Bulk Dataset Testing":
    st.header("Bulk Dataset Testing")
    st.info("Dataset upload and testing will appear here.")

elif page == "AI Model Insights":
    st.header("AI Model Insights")
    st.info("Model visualizations will appear here.")
