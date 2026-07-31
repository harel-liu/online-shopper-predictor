## Section 1 — Imports and loading the model
import joblib
import streamlit as st
import numpy as np
import pandas as pd
import os

# Same-folder .pkl (required for Streamlit Cloud). @st.cache_resource = the lab's
# "caches resource-heavy operations" note, so the pipeline loads once, not every rerun.
@st.cache_resource
def load_model():
    return joblib.load("final_model.pkl")

model = load_model()

# Engineered features are built OUTSIDE the pipeline, so rebuild them here IDENTICALLY
# to the notebook before the raw row goes into the pipeline.
def add_engineered_features(data):
    d = data.copy()
    d["TotalPages"] = d["Administrative"] + d["Informational"] + d["ProductRelated"]
    d["AvgTimePerProductPage"] = np.where(
        d["ProductRelated"] > 0, d["ProductRelated_Duration"] / d["ProductRelated"], 0)
    d["ProductPageRatio"] = np.where(
        d["TotalPages"] > 0, d["ProductRelated"] / d["TotalPages"], 0)
    return d


## Section 2 — Page title and input widgets
st.title("🛒 Online Shopper Purchase Predictor")
st.write("Predict whether a browsing session will convert, so we can nudge high-intent visitors in real time.")

# Input options (the high-impact drivers from feature importance)
months        = ['Feb', 'Mar', 'May', 'June', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# User inputs
page_values     = st.slider("PageValues (avg value of pages visited)", 0.0, 400.0, 15.0)
product_related = st.slider("Product-related pages viewed", 0, 700, 20)
product_dur     = st.slider("Time on product pages (seconds)", 0.0, 50000.0, 1200.0)
bounce_rate     = st.slider("Bounce rate", 0.0, 0.2, 0.02)
exit_rate       = st.slider("Exit rate", 0.0, 0.2, 0.04)
month_selected  = st.selectbox("Month", months)


## Section 3 — Predict on button click
if st.button("Predict purchase intent"):

    # Input validation -> user-facing error (A-tier rubric requirement)
    if exit_rate < bounce_rate:
        st.error("Exit rate cannot be lower than bounce rate — please check your inputs.")
    else:
        # Build a one-row DataFrame with EVERY raw column the pipeline was trained on.
        # Widgets cover the key drivers; the rest use sensible defaults.
        df_input = pd.DataFrame({
            "Administrative": [0], "Administrative_Duration": [0.0],
            "Informational": [0], "Informational_Duration": [0.0],
            "ProductRelated": [product_related], "ProductRelated_Duration": [product_dur],
            "BounceRates": [bounce_rate], "ExitRates": [exit_rate],
            "PageValues": [page_values], "SpecialDay": [0.0],
            "Month": [month_selected], "OperatingSystems": [1], "Browser": [1],
            "Region": [1], "TrafficType": [1],
            "VisitorType": ["Returning_Visitor"], "Weekend": [False],
        })

        # Add engineered features, then let the Pipeline handle scaling + one-hot internally.
        # No get_dummies / reindex needed — that's the difference from the lab's bare model.
        # Features removed in Iteration 2 (feature selection) — model expects the reduced set
        drop_features = ["Weekend", "SpecialDay", "Informational", "Informational_Duration",
                        "OperatingSystems", "Browser", "Region", "VisitorType"]
        
        df_input = add_engineered_features(df_input).drop(columns=drop_features)

        try:
            proba = model.predict_proba(df_input)[0, 1]   # P(Revenue = True)
            st.metric("Purchase probability", f"{proba:.1%}")
            if proba >= 0.5:
                st.success("High intent → trigger a discount / free-shipping prompt now.")
            else:
                st.info("Low intent → hold spend; optionally show an exit-intent offer.")
        except Exception as e:
            st.error(f"Could not score this session: {e}")


## Section 4 — Custom page styling (optional, from the lab)
st.markdown(
    """
    <style>
    .stApp { background-color: #f5f7fa; }
    </style>
    """,
    unsafe_allow_html=True
)