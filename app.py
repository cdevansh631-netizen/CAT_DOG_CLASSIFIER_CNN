
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download


# ==============================
# MODEL CONFIGURATION
# ==============================

HF_REPO_ID = "itsdev8279/Cat_Dog_Classifier_CNN"
MODEL_FILENAME = "cat_dog_model.keras"

IMAGE_SIZE = (256, 256)
CLASS_NAMES = ("Cat", "Dog")
NEITHER_THRESHOLD = 0.80


# ==============================
# STREAMLIT CONFIGURATION
# ==============================

st.set_page_config(
    page_title="PawScout | Cat & Dog Classifier",
    page_icon="🐾",
    layout="wide",
)


# ==============================
# LOAD MODEL FROM HUGGING FACE
# ==============================

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILENAME
    )

    return tf.keras.models.load_model(
        model_path,
        compile=False
    )


# ==============================
# IMAGE PREPROCESSING
# ==============================

def preprocess_image(image):

    image = ImageOps.exif_transpose(image).convert("RGB")

    image = ImageOps.fit(
        image,
        IMAGE_SIZE,
        method=Image.Resampling.LANCZOS
    )

    array = np.asarray(image, dtype=np.float32) / 255.0

    return np.expand_dims(array, axis=0)


# ==============================
# PREDICTION
# ==============================

def predict(model, image):

    dog_probability = float(
        model.predict(
            preprocess_image(image),
            verbose=0
        )[0][0]
    )

    dog_probability = min(max(dog_probability, 0.0), 1.0)

    cat_probability = 1.0 - dog_probability

    label_index = 1 if dog_probability >= 0.5 else 0

    confidence = max(cat_probability, dog_probability)

    label = (
        CLASS_NAMES[label_index]
        if confidence >= NEITHER_THRESHOLD
        else "Neither"
    )

    return label, confidence, cat_probability, dog_probability


# ==============================
# CUSTOM CSS
# ==============================

st.markdown(
    """
    <style>
    :root {
        --ink: #111827;
        --muted-ink: #475569;
        --accent: #5b6ee1;
        --accent-light: #eef0ff;
        --line: #e2e8f0;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 12% 0%, rgba(219, 234, 254, .72), transparent 36%),
            radial-gradient(ellipse at 92% 8%, rgba(255, 237, 213, .72), transparent 32%),
            #f7f8fc;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, .94);
        border-right: 1px solid var(--line);
    }

    .stApp, .stApp * {
        color: var(--ink) !important;
    }

    .stApp p, .stApp label, .stApp span, .stApp button,
    .stApp caption, .stApp small, .stApp h1, .stApp h2, .stApp h3,
    .stApp h4, .stApp strong, .stApp b {
        color: var(--ink) !important;
        font-weight: 700 !important;
    }

    .hero {
        padding: 1.35rem 0 1rem;
    }

    .hero-badge {
        display: inline-block;
        background: #ffffff;
        border: 1px solid #dbe4ff;
        border-radius: 999px;
        color: var(--ink) !important;
        font-size: .82rem;
        font-weight: 800;
        padding: .38rem .8rem;
        margin-bottom: .7rem;
    }

    .hero-title {
        color: var(--ink) !important;
        font-size: clamp(2rem, 4vw, 3.1rem);
        font-weight: 900 !important;
        letter-spacing: -.045em;
        line-height: 1.08;
        margin: 0;
    }

    .hero-copy {
        color: var(--muted-ink) !important;
        font-size: 1.05rem;
        font-weight: 600 !important;
        margin: .65rem 0 0;
    }

    .section-heading {
        color: var(--ink) !important;
        font-size: 1.15rem;
        font-weight: 850 !important;
        margin: 0 0 .25rem;
    }

    .section-copy {
        color: var(--muted-ink) !important;
        font-size: .92rem;
        font-weight: 600 !important;
        margin: 0 0 1rem;
    }

    .model-name {
        background: #edf2ff !important;
        border: 1px solid #d3ddfa;
        border-radius: 10px;
        color: #111827 !important;
        font-family: monospace;
        font-size: .88rem;
        font-weight: 800;
        padding: .65rem .75rem;
        -webkit-text-fill-color: #111827 !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255, 255, 255, .96);
        border: 1px solid var(--line) !important;
        border-radius: 20px !important;
        box-shadow: 0 12px 34px rgba(31, 45, 76, .07);
        transition: box-shadow .2s ease, transform .2s ease;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        box-shadow: 0 16px 42px rgba(31, 45, 76, .11);
        transform: translateY(-2px);
    }

    [data-testid="stFileUploaderDropzone"] {
        background: #f5f7ff !important;
        border: 2px dashed #aebcf2 !important;
        border-radius: 16px !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: #e8edff !important;
        border: 1px solid #b9c5f3 !important;
        border-radius: 10px !important;
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        font-weight: 800 !important;
        transition: background .2s ease, transform .2s ease;
    }

    [data-testid="stFileUploaderDropzone"] button:hover {
        background: #dce4ff !important;
        transform: translateY(-1px);
    }

    [data-testid="stCameraInput"] button,
    [data-testid="stButton"] button {
        border-radius: 10px !important;
        font-weight: 800 !important;
    }

    [data-testid="stProgress"] > div > div {
        background: linear-gradient(90deg, #7185f2, #9a78e8);
        border-radius: 999px;
    }

    .result-label {
        color: var(--muted-ink) !important;
        font-size: .86rem;
        font-weight: 800 !important;
        letter-spacing: .08em;
        text-transform: uppercase;
    }

    .result-animal {
        color: var(--ink) !important;
        font-size: 2.5rem;
        font-weight: 900 !important;
        letter-spacing: -.04em;
        margin: .2rem 0 .1rem;
    }

    .confidence-pill {
        display: inline-block;
        background: var(--accent-light);
        border: 1px solid #d8ddff;
        border-radius: 999px;
        color: #29377f !important;
        font-size: .9rem;
        font-weight: 800 !important;
        padding: .4rem .75rem;
        margin: .2rem 0 1.2rem;
    }

    .empty-state {
        align-items: center;
        background: #f8f9ff;
        border: 1px dashed #c9d1ea;
        border-radius: 16px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-height: 245px;
        padding: 1.2rem;
        text-align: center;
    }

    .empty-icon {
        font-size: 2.5rem;
        margin-bottom: .5rem;
    }

    .empty-title {
        color: var(--ink) !important;
        font-size: 1.15rem;
        font-weight: 850 !important;
        margin-bottom: .25rem;
    }

    .empty-copy {
        color: var(--muted-ink) !important;
        font-size: .9rem;
        font-weight: 600 !important;
        margin: 0;
    }

    .footer {
        color: var(--muted-ink) !important;
        font-size: .82rem;
        font-weight: 700 !important;
        padding: 1.2rem 0 .3rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================
# SIDEBAR
# ==============================

with st.sidebar:

    st.markdown("## 🐾 PawScout")

    st.caption("Your friendly cat & dog identifier")

    st.divider()

    st.markdown("**How it works**")

    st.write(
        "Choose a photo or use your camera. PawScout analyzes the image "
        "at 256 × 256 pixels and estimates whether it shows a cat or dog."
    )

    st.markdown("**Model**")

    st.markdown(
        f'<div class="model-name">{MODEL_FILENAME}</div>',
        unsafe_allow_html=True,
    )

    st.caption("Binary model · below 80% confidence is shown as Neither")


# ==============================
# MAIN HEADER
# ==============================

st.markdown(
    """
    <div class="hero">
      <div class="hero-badge">🐾 &nbsp; PAWSCOUT IMAGE CLASSIFIER</div>
      <h1 class="hero-title">Who's that good-looking pet?</h1>
      <p class="hero-copy">Drop in a photo and let the model meet your furry friend.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==============================
# LOAD MODEL
# ==============================

try:

    model = load_model()

except Exception as exc:

    st.error(f"Could not load the model: {exc}")

    st.stop()


# ==============================
# IMAGE AND RESULT COLUMNS
# ==============================

image_column, result_column = st.columns(
    [1.05, 0.95],
    gap="large"
)

image = None


# ==============================
# IMAGE UPLOAD / CAMERA
# ==============================

with image_column:

    with st.container(border=True):

        st.markdown(
            '<p class="section-heading">Add a pet photo</p>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<p class="section-copy">Upload an image or snap one with your camera.</p>',
            unsafe_allow_html=True
        )

        image_source = st.radio(
            "Choose image source",
            ("Upload photo", "Use camera"),
            horizontal=True,
            label_visibility="collapsed",
        )

        image_file = (
            st.file_uploader(
                "Choose an image",
                type=["jpg", "jpeg", "png", "webp"],
                help="Use a JPG, PNG, or WebP image.",
                label_visibility="collapsed",
            )
            if image_source == "Upload photo"
            else st.camera_input("Take a photo")
        )

        if image_file is None:

            st.markdown(
                """
                <div class="empty-state">
                  <div class="empty-icon">📷</div>
                  <div class="empty-title">Your pet goes here</div>
                  <p class="empty-copy">Choose a clear photo to get started.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:

            try:

                image = ImageOps.exif_transpose(
                    Image.open(image_file)
                ).convert("RGB")

                st.image(
                    image,
                    use_container_width=True
                )

            except (OSError, ValueError) as exc:

                st.error(f"Could not open this image: {exc}")


# ==============================
# PREDICTION RESULT
# ==============================

with result_column:

    with st.container(border=True):

        st.markdown(
            '<p class="section-heading">The result</p>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<p class="section-copy">Your prediction and confidence, at a glance.</p>',
            unsafe_allow_html=True
        )

        if image is None:

            st.markdown(
                """
                <div class="empty-state">
                  <div class="empty-icon">✨</div>
                  <div class="empty-title">Ready when you are</div>
                  <p class="empty-copy">Add a photo and your prediction will appear here.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        else:

            try:

                label, confidence, cat_probability, dog_probability = predict(
                    model,
                    image
                )

                top_match = (
                    CLASS_NAMES[1]
                    if dog_probability >= cat_probability
                    else CLASS_NAMES[0]
                )

                emoji = (
                    "🐱" if label == CLASS_NAMES[0]
                    else "🐶" if label == CLASS_NAMES[1]
                    else "🐾"
                )

                confidence_text = (
                    f"Top match: {top_match} · {confidence:.1%} (below 80% cutoff)"
                    if label == "Neither"
                    else f"{confidence:.1%} confidence"
                )

                st.markdown(
                    f'<p class="result-label">PawScout thinks this is a</p>'
                    f'<p class="result-animal">{emoji} {label}</p>'
                    f'<span class="confidence-pill">{confidence_text}</span>',
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"**{CLASS_NAMES[0]}** · {cat_probability:.1%}"
                )

                st.progress(cat_probability)

                st.markdown(
                    f"**{CLASS_NAMES[1]}** · {dog_probability:.1%}"
                )

                st.progress(dog_probability)

            except Exception as exc:

                st.error(f"Could not analyze this image: {exc}")


# ==============================
# FOOTER
# ==============================

st.markdown(
    '<p class="footer">Made for curious humans and their cats & dogs 🐾</p>',
    unsafe_allow_html=True,
)
