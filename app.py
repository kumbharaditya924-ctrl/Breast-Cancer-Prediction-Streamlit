import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_breast_cancer

# Page Config
st.set_page_config(
    page_title="Breast Cancer Predictor", page_icon="🔬", layout="wide"
)

st.title("🔬 Breast Cancer Diagnostic & Prediction App")
st.write(
    "Adjust key feature parameters in the sidebar to perform real-time classification."
)


# Load artifacts
@st.cache_resource
def load_artifacts():
    model = joblib.load("cancer_classifier_model.pkl")
    scaler = joblib.load("cancer_scaler.pkl")
    cancer_data = load_breast_cancer()
    return model, scaler, cancer_data


try:
    model, scaler, cancer_data = load_artifacts()
except Exception:
    st.error(
        "Please run `train_pipeline.py` first to generate model artifacts!"
    )
    st.stop()

# Sidebar for Inputs
st.sidebar.header("Input Key Cell Measurements")


def user_input_features():
    features = {}
    features["mean radius"] = st.sidebar.slider(
        "Mean Radius", 6.0, 30.0, 14.12
    )
    features["mean texture"] = st.sidebar.slider(
        "Mean Texture", 9.0, 40.0, 19.28
    )
    features["mean perimeter"] = st.sidebar.slider(
        "Mean Perimeter", 43.0, 190.0, 91.96
    )
    features["mean area"] = st.sidebar.slider(
        "Mean Area", 143.0, 2500.0, 654.88
    )
    features["mean smoothness"] = st.sidebar.slider(
        "Mean Smoothness", 0.05, 0.16, 0.096
    )
    features["mean compactness"] = st.sidebar.slider(
        "Mean Compactness", 0.02, 0.35, 0.104
    )
    features["mean concavity"] = st.sidebar.slider(
        "Mean Concavity", 0.0, 0.43, 0.088
    )
    features["mean concave points"] = st.sidebar.slider(
        "Mean Concave Points", 0.0, 0.20, 0.048
    )

    # Fill remaining features with dataset mean values for complete predictions
    full_features = {}
    mean_vals = cancer_data.data.mean(axis=0)

    for i, col_name in enumerate(cancer_data.feature_names):
        if col_name in features:
            full_features[col_name] = features[col_name]
        else:
            full_features[col_name] = mean_vals[i]

    return pd.DataFrame(full_features, index=[0]), pd.DataFrame(
        features, index=[0]
    )


full_df, display_df = user_input_features()

st.subheader("Selected Input Features")
st.dataframe(display_df)

# Prediction Logic
if st.button("Predict Diagnostic Result"):
    model_type = str(type(model).__name__)

    if "SVC" in model_type or "KNeighbors" in model_type:
        scaled_input = scaler.transform(full_df)
        pred = model.predict(scaled_input)
        probs = (
            model.predict_proba(scaled_input)[0]
            if hasattr(model, "predict_proba")
            else None
        )
    else:
        pred = model.predict(full_df)
        probs = (
            model.predict_proba(full_df)[0]
            if hasattr(model, "predict_proba")
            else None
        )

    prediction_class = cancer_data.target_names[pred[0]]

    st.markdown("---")
    if prediction_class == "benign":
        st.success(
            f"### Result: **{prediction_class.upper()}** (Non-Cancerous)"
        )
    else:
        st.error(f"### Result: **{prediction_class.upper()}** (Malignant)")

    if probs is not None:
        prob_df = pd.DataFrame(
            {"Class": cancer_data.target_names, "Probability": probs}
        )
        st.bar_chart(prob_df.set_index("Class"))