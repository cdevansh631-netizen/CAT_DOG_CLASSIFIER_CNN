
import os

os.environ["KERAS_BACKEND"] = "tensorflow"

import numpy as np
import streamlit as st
import keras

from PIL import Image, ImageOps
from huggingface_hub import hf_hub_download


# ---------------- CONFIGURATION ----------------

HF_REPO_ID = "itsdev8279/Cat_Dog_Classifier_CNN"
MODEL_FILENAME = "cat_dog_model.keras"

IMAGE_SIZE = (256, 256)
CLASS_NAMES = ("Cat", "Dog")
NEITHER_THRESHOLD = 0.80


st.set_page_config(
    page_title="PawScout | Cat & Dog Classifier",
    page_icon="🐾",
    layout="wide",
)


# ---------------- KERAS COMPATIBILITY ----------------

class CompatibleGlorotUniform(keras.initializers.GlorotUniform):

    def __init__(
        self,
        seed=None,
        input_axes=None,
        output_axes=None,
        **kwargs
    ):
        super().__init__(seed=seed, **kwargs)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=MODEL_FILENAME
    )

    model = keras.models.load_model(
        model_path,
        compile=False,
        custom_objects={
            "GlorotUniform": CompatibleGlorotUniform,
            "keras.initializers>GlorotUniform":
                CompatibleGlorotUniform
        }
    )

    return model


# ---------------- IMAGE PREPROCESSING ----------------

def preprocess_image(image):

    image = ImageOps.exif_transpose(image)

    image = image.convert("RGB")

    image = ImageOps.fit(
        image,
        IMAGE_SIZE,
        method=Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ---------------- PREDICTION ----------------

def predict(image, model):

    processed_image = preprocess_image(image)

    prediction = model.predict(
        processed_image,
        verbose=0
    )

    dog_probability = float(prediction[0][0])

    dog_probability = np.clip(
        dog_probability,
        0.0,
        1.0
    )

    cat_probability = 1.0 - dog_probability

    probabilities = {
        "Cat": float(cat_probability),
        "Dog": float(dog_probability)
    }

    predicted_class = max(
        probabilities,
        key=probabilities.get
    )

    confidence = probabilities[predicted_class]

    if confidence < NEITHER_THRESHOLD:
        predicted_class = "Neither"

    return predicted_class, confidence, probabilities


# ---------------- CUSTOM CSS ----------------

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #101827, #17243a);
        color: white;
    }

    .main-title {
        text-align: center;
        font-size: 48px;
        font-weight: 800;
        color: #ffffff;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #b9c6d8;
        font-size: 17px;
        margin-bottom: 35px;
    }

    .result-card {
        background: #202e43;
        border: 1px solid #34465f;
        border-radius: 18px;
        padding: 25px;
        text-align: center;
        margin-top: 15px;
    }

    .result-label {
        font-size: 32px;
        font-weight: 800;
        color: #ffffff;
    }

    .confidence {
        color: #a9bad0;
        font-size: 16px;
        margin-top: 8px;
    }

    .stButton button {
        width: 100%;
        border-radius: 10px;
        background-color: #4f8cff;
        color: white;
        border: none;
        font-weight: bold;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🐾 PawScout")

    st.write(
        "An AI-powered Cat and Dog image classifier."
    )

    st.divider()

    st.subheader("About")

    st.write(
        "Upload an image or use your camera "
        "to classify whether it contains a cat or dog."
    )

    st.caption(
        "Model: CNN | Input: 256 × 256"
    )

    st.caption(
        "Classification threshold: 80%"
    )


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🐾 PawScout</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Discover whether your image contains a Cat or Dog'
    '</div>',
    unsafe_allow_html=True
)


# ---------------- LOAD MODEL ----------------

try:

    with st.spinner("Loading AI model..."):

        model = load_model()

except Exception as error:

    st.error("Unable to load the AI model.")

    st.exception(error)

    st.stop()


# ---------------- IMAGE INPUT ----------------

input_method = st.radio(
    "Choose image input method:",
    ["Upload Image", "Use Camera"],
    horizontal=True
)

image = None

if input_method == "Upload Image":

    uploaded_file = st.file_uploader(
        "Upload a Cat or Dog image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file)

else:

    camera_image = st.camera_input(
        "Capture an image"
    )

    if camera_image is not None:

        image = Image.open(camera_image)


# ---------------- DISPLAY & PREDICT ----------------

if image is not None:

    st.divider()

    col1, col2 = st.columns(
        [1, 1],
        gap="large"
    )

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            image,
            use_container_width=True
        )

    with col2:

        st.subheader("Prediction")

        try:

            predicted_class, confidence, probabilities = predict(
                image,
                model
            )

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            if predicted_class == "Neither":

                st.markdown(
                    '<div class="result-label">🤔 Neither</div>',
                    unsafe_allow_html=True
                )

                st.write(
                    "The model is not confident enough "
                    "to classify this image as a Cat or Dog."
                )

            elif predicted_class == "Cat":

                st.markdown(
                    '<div class="result-label">🐱 Cat</div>',
                    unsafe_allow_html=True
                )

            else:

                st.markdown(
                    '<div class="result-label">🐶 Dog</div>',
                    unsafe_allow_html=True
                )

            st.markdown(
                f'<div class="confidence">'
                f'Confidence: {confidence * 100:.2f}%'
                f'</div>',
                unsafe_allow_html=True
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

            st.write("### Class Probabilities")

            st.write(
                f"🐱 Cat: {probabilities['Cat'] * 100:.2f}%"
            )

            st.progress(
                probabilities["Cat"]
            )

            st.write(
                f"🐶 Dog: {probabilities['Dog'] * 100:.2f}%"
            )

            st.progress(
                probabilities["Dog"]
            )

        except Exception as error:

            st.error("Prediction failed.")

            st.exception(error)


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#9aabc0;">
        Built with ❤️ using Python, TensorFlow and Streamlit
        <br>
        PawScout | Cat & Dog Classifier
    </div>
    """,
    unsafe_allow_html=True
)
