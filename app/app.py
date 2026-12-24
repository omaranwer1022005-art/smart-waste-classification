from __future__ import annotations

import os
import sys
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.inference.predictor import WastePredictor

st.set_page_config(
    page_title="Smart Waste Classification",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg, #f4faf5 0%, #ffffff 42%); }
      .main-title { color: #14532d; font-weight: 800; letter-spacing: -1px; }
      .subtitle { color: #52665a; font-size: 1.05rem; }
      .result-card { background: #eaf6ed; border: 1px solid #c8e6ce; padding: 1.15rem; border-radius: 14px; }
      div[data-testid="stMetric"] { background: #f4faf5; border: 1px solid #dceee0; padding: 12px; border-radius: 12px; }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the trained waste-classification model...")
def get_predictor() -> WastePredictor:
    return WastePredictor(device="cpu")


st.markdown('<h1 class="main-title">♻️ Smart Waste Classification</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">An AI-powered image classifier for nine common waste categories. Upload an image to see the model prediction.</p>',
    unsafe_allow_html=True,
)

if "upload_version" not in st.session_state:
    st.session_state.upload_version = 0

with st.sidebar:
    st.header("About this project")
    st.write(
        "Smart Waste Classification uses a convolutional neural network (CNN) trained on the RealWaste dataset to classify waste images into nine categories."
    )
    st.divider()
    st.subheader("Model information")
    st.write("**Architecture:** Custom CNN (4 convolutional blocks)")
    st.write("**Classes:** 9")
    st.write("**Input size:** 224 × 224")
    st.write("**Inference:** CPU-compatible")
    st.caption("Previously reported test accuracy: 78.26%. This is a historical project result, not a newly run evaluation in this hosted app.")
    st.divider()
    github_url = os.environ.get("GITHUB_REPOSITORY_URL")
    if github_url:
        st.markdown(f"[View the source code on GitHub]({github_url})")
    else:
        st.caption("The GitHub repository link will appear here after the repository is published.")

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    st.subheader("1. Upload a waste image")
    uploaded = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Upload a clear image containing one main waste item. Maximum size: 10 MB.",
        key=f"waste_upload_{st.session_state.upload_version}",
    )
    if uploaded is not None:
        if uploaded.size > 10 * 1024 * 1024:
            st.error("The image is larger than 10 MB. Please upload a smaller image.")
            uploaded = None
        else:
            try:
                with Image.open(BytesIO(uploaded.getvalue())) as source:
                    preview = source.convert("RGB")
                    preview.load()
                st.image(preview, caption="Uploaded image", use_container_width=True)
            except (UnidentifiedImageError, OSError, ValueError):
                st.error("This file could not be read as a valid image. Try another JPG, PNG, or WEBP file.")
                uploaded = None

    classify = st.button("Classify image", type="primary", use_container_width=True, disabled=uploaded is None)
    if st.button("Reset", use_container_width=True):
        st.session_state.upload_version += 1
        st.rerun()

with right:
    st.subheader("2. Classification result")
    if classify and uploaded is not None:
        try:
            with Image.open(BytesIO(uploaded.getvalue())) as source:
                image_for_prediction = source.convert("RGB")
            with st.spinner("Analyzing the image..."):
                result = get_predictor().predict(image_for_prediction)

            st.markdown('<div class="result-card">', unsafe_allow_html=True)
            st.markdown("#### Top predicted category")
            st.markdown(f"## {result['candidate']}")
            st.markdown("</div>", unsafe_allow_html=True)
            st.metric("Prediction confidence", f"{result['confidence'] * 100:.2f}%")

            if result["accepted"]:
                st.success("The prediction passed the configured uncertainty heuristic.")
            else:
                st.warning(
                    "Treat this as a candidate prediction: it did not pass the configured confidence/entropy heuristic. This heuristic is not a guaranteed unknown-object detector."
                )

            st.subheader("Class probabilities")
            probabilities = pd.DataFrame(
                {"Class": list(result["probabilities"].keys()), "Probability": list(result["probabilities"].values())}
            ).set_index("Class")
            st.bar_chart(probabilities)
            st.caption(f"Predictive entropy: {result['entropy']:.3f}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
    else:
        st.info("Upload an image and select **Classify image** to view the prediction and class probabilities.")

st.divider()
st.subheader("Supported waste categories")
classes = [
    "Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
    "Paper", "Plastic", "Textile Trash", "Vegetation",
]
cols = st.columns(3)
for i, name in enumerate(classes):
    cols[i % 3].markdown(f"- {name}")

st.divider()
st.caption("This application provides an image-classification estimate for educational and demonstration purposes. It may misclassify images, especially images that are blurry, mixed, or outside the nine training categories.")
