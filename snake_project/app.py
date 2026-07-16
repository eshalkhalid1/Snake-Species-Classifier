"""
app.py
======
Streamlit web app for snake species classification.

Features:
  • Single image upload + prediction with confidence bar chart
  • Batch upload (multiple images at once)
  • Top-3 predictions with confidence scores
  • Handles unexpected / non-snake inputs gracefully

Run locally:
    streamlit run app.py

On Hugging Face Spaces the app starts automatically.
"""

import json
import os

import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🐍 Snake Species Classifier",
    page_icon="🐍",
    layout="centered"
)


# ── Load model (cached so it only loads once) ─────────────────────────────────
@st.cache_resource
def load_model():
    model_path  = "snake_model_final.keras"
    names_path  = "snake_model_final_classes.json"

    if not os.path.exists(model_path):
        st.error(
            f"Model file `{model_path}` not found. "
            "Please place it in the same folder as app.py."
        )
        st.stop()

    model = tf.keras.models.load_model(model_path)

    if os.path.exists(names_path):
        with open(names_path) as f:
            class_names = json.load(f)
    else:
        st.error(
            f"Class names file `{names_path}` not found. "
            "It should have been saved alongside the model during training."
        )
        st.stop()

    return model, class_names


model, CLASS_NAMES = load_model()
IMG_SIZE = (224, 224)


# ── Preprocessing ─────────────────────────────────────────────────────────────
def preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """
    Converts a PIL Image to the format the model expects:
      - RGB (in case PNG has alpha channel)
      - Resized to 224×224
      - Expanded to batch dimension (1, 224, 224, 3)
      - Raw 0–255 values (EfficientNetB3 handles normalisation internally)
    """
    img = pil_image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


# ── Prediction ────────────────────────────────────────────────────────────────
def predict(pil_image: Image.Image, top_k: int = 3):
    """
    Returns a list of (class_name, confidence_percent) for the top_k predictions.
    """
    arr         = preprocess_image(pil_image)
    probs       = model.predict(arr, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][:top_k]
    return [(CLASS_NAMES[i], float(probs[i]) * 100) for i in top_indices]


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🐍 Snake Species Classifier")
st.markdown(
    "Upload a photo of a snake and the model will identify the species. "
    f"Trained on **{len(CLASS_NAMES)} species**."
)

# Sidebar info
with st.sidebar:
    st.header("About")
    st.markdown(
        "This app uses **EfficientNetB3** fine-tuned on a cleaned snake "
        "species dataset. It returns the top 3 predicted species with "
        "confidence scores."
    )
    st.markdown("---")
    st.subheader("Supported Species")
    for name in CLASS_NAMES:
        st.markdown(f"- {name}")

# ── Tabs: Single vs Batch ─────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["Single Image", "Batch Upload"])

# ── Tab 1: Single Image ───────────────────────────────────────────────────────
with tab1:
    uploaded_file = st.file_uploader(
        "Upload a snake image",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        key="single"
    )

    if uploaded_file:
        try:
            img = Image.open(uploaded_file)
        except Exception:
            st.error("Could not open the uploaded file. Please upload a valid image.")
            st.stop()

        col1, col2 = st.columns([1, 1])

        with col1:
            st.image(img, caption="Uploaded Image", use_column_width=True)

        with col2:
            with st.spinner("Classifying..."):
                results = predict(img, top_k=3)

            top_name, top_conf = results[0]

            # Confidence threshold: warn if model isn't sure
            if top_conf < 40:
                st.warning(
                    "⚠️ The model is not confident about this image. "
                    "It may not be a snake, or the image quality is low."
                )

            st.subheader("Prediction")
            st.metric("Species", top_name)
            st.metric("Confidence", f"{top_conf:.1f}%")

            st.markdown("**Top 3 Predictions:**")
            for rank, (name, conf) in enumerate(results, 1):
                st.markdown(f"`#{rank}` **{name}**")
                st.progress(int(conf), text=f"{conf:.1f}%")

# ── Tab 2: Batch Upload ───────────────────────────────────────────────────────
with tab2:
    uploaded_files = st.file_uploader(
        "Upload multiple snake images",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        key="batch"
    )

    if uploaded_files:
        st.markdown(f"**{len(uploaded_files)} image(s) uploaded.** Running predictions...")

        for uploaded_file in uploaded_files:
            try:
                img = Image.open(uploaded_file)
            except Exception:
                st.error(f"Could not open {uploaded_file.name}. Skipping.")
                continue

            with st.spinner(f"Classifying {uploaded_file.name}..."):
                results = predict(img, top_k=3)

            top_name, top_conf = results[0]

            with st.expander(f"📸 {uploaded_file.name}  →  {top_name} ({top_conf:.1f}%)"):
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.image(img, use_column_width=True)
                with col2:
                    if top_conf < 40:
                        st.warning("Low confidence — may not be a recognisable snake.")
                    for rank, (name, conf) in enumerate(results, 1):
                        st.markdown(f"`#{rank}` **{name}**")
                        st.progress(int(conf), text=f"{conf:.1f}%")

        st.success("Batch classification complete!")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Snake Classification Project · EfficientNetB3 · TensorFlow")
