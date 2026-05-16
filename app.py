import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chest X-Ray Pneumonia Detector",
    page_icon="🫁",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f0f4f8; }
    .stApp { font-family: 'Segoe UI', sans-serif; }
    .result-box {
        padding: 20px;
        border-radius: 12px;
        text-align: center;
        margin-top: 20px;
        font-size: 22px;
        font-weight: bold;
    }
    .pneumonia {
        background-color: #ffe5e5;
        border: 2px solid #e63946;
        color: #e63946;
    }
    .normal {
        background-color: #e5f9e0;
        border: 2px solid #2dc653;
        color: #2dc653;
    }
    .confidence-bar { margin-top: 10px; }
    .header-title {
        font-size: 36px;
        font-weight: 800;
        color: #0a2342;
        text-align: center;
    }
    .sub-title {
        font-size: 16px;
        color: #64748b;
        text-align: center;
        margin-bottom: 30px;
    }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
IMAGE_SIZE = 200
CLASSES    = ["NORMAL", "PNEUMONIA"]
MODEL_PATH = "NP_Pneumonia_detect.h5"

@st.cache_resource(show_spinner="Loading model...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file **{MODEL_PATH}** not found. "
                 "Please upload it to the repo root.")
        st.stop()
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/1/13/"
        "Chest_radiograph_in_influenza_and_Haemophilus_influenzae.jpg/"
        "220px-Chest_radiograph_in_influenza_and_Haemophilus_influenzae.jpg",
        use_container_width=True,
    )
    st.markdown("### About")
    st.info(
        "This app uses a **CNN model** trained on chest X-ray images "
        "to classify whether a patient has **Pneumonia** or is **Normal**.\n\n"
        "**Dataset:** NIH / Kaggle Chest X-Ray Images\n\n"
        "**Model:** Custom CNN (2× Conv + MaxPool + Dense)"
    )
    st.markdown("### How to use")
    st.markdown(
        "1. Upload a chest X-ray image (JPG/PNG)\n"
        "2. The model will predict the result\n"
        "3. Confidence score shows model certainty"
    )
    st.markdown("---")
    st.caption("⚠️ For educational purposes only. Not a medical diagnosis tool.")

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="header-title">🫁 Chest X-Ray Pneumonia Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Upload a chest X-ray image to detect Pneumonia using Deep Learning</div>', unsafe_allow_html=True)

# ── Upload ────────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload Chest X-Ray Image",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG, PNG"
)

# ── Predict ───────────────────────────────────────────────────────────────────
def preprocess(image: Image.Image) -> np.ndarray:
    """Convert PIL image → numpy array ready for model."""
    img = np.array(image.convert("RGB"))          # ensure 3 channels
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img / 255.0                              # normalise
    return np.expand_dims(img, axis=0)             # add batch dim


if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### Uploaded X-Ray")
        st.image(image, use_container_width=True)

    with col2:
        st.markdown("#### Prediction Result")

        with st.spinner("Analysing X-Ray..."):
            processed   = preprocess(image)
            prediction  = model.predict(processed)           # shape (1, 2)
            pred_class  = int(np.argmax(prediction, axis=1)[0])
            confidence  = float(prediction[0][pred_class]) * 100
            label       = CLASSES[pred_class]

        # Result box
        css_class = "pneumonia" if label == "PNEUMONIA" else "normal"
        icon      = "🔴" if label == "PNEUMONIA" else "🟢"
        st.markdown(
            f'<div class="result-box {css_class}">'
            f'{icon} {label}<br>'
            f'<span style="font-size:16px;font-weight:400;">'
            f'Confidence: {confidence:.1f}%</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Confidence bars for both classes
        st.markdown("#### Class Probabilities")
        for i, cls in enumerate(CLASSES):
            prob = float(prediction[0][i]) * 100
            color = "#e63946" if cls == "PNEUMONIA" else "#2dc653"
            st.markdown(f"**{cls}**")
            st.progress(int(prob))
            st.caption(f"{prob:.1f}%")

        # Clinical note
        if label == "PNEUMONIA":
            st.warning(
                "⚠️ The model detected signs of Pneumonia. "
                "Please consult a qualified radiologist or physician."
            )
        else:
            st.success(
                "✅ The model found no signs of Pneumonia. "
                "Always verify with a medical professional."
            )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
col_a, col_b, col_c = st.columns(3)
with col_a:
    st.metric("Image Size", f"{IMAGE_SIZE}×{IMAGE_SIZE}")
with col_b:
    st.metric("Model", "Custom CNN")
with col_c:
    st.metric("Classes", "2 (Normal / Pneumonia)")

st.caption("Built with TensorFlow · Keras · OpenCV · Streamlit")
