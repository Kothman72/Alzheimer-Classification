import os
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageOps
from streamlit.errors import StreamlitSecretNotFoundError

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "model"
MODEL_FILENAME = "best_model.keras"
KAGGLE_KERNEL = "kothman72yahoocom/alzheimer-classification"
CLASS_NAMES = (
    "MildDemented",
    "ModerateDemented",
    "NonDemented",
    "VeryMildDemented",
)
IMAGE_SIZE = (128, 128)

load_dotenv(PROJECT_DIR / ".env")

st.set_page_config(
    page_title="Alzheimer MRI Classifier",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(145deg, #f5f8fc 0%, #edf3fa 100%); }
    .block-container { max-width: 1100px; padding-top: 2rem; }
    .hero {
        padding: 2rem 2.2rem;
        border-radius: 20px;
        background: linear-gradient(115deg, #142d4e, #236b78);
        color: white;
        margin-bottom: 1.4rem;
    }
    .hero h1 { color: white; margin-bottom: .35rem; }
    .hero p { color: #e2eff5; margin-bottom: 0; font-size: 1.05rem; }
    .notice {
        padding: 1rem 1.2rem;
        border-radius: 12px;
        background: #fff7e6;
        border-left: 5px solid #e8a23a;
        color: #523b14;
        margin: 1rem 0 1.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>Alzheimer MRI Classifier</h1>
      <p>Research prototype · CNN image classification · Four model output classes</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    "**Workflow:** fetch the trained model in the sidebar → upload an MRI image "
    "→ classify and review the model scores."
)

st.markdown(
    """
    <div class="notice">
      <strong>Important:</strong> This research prototype is not a medical device and
      does not diagnose Alzheimer’s disease. Its output may be wrong and must not be
      used for medical decisions. Consult a qualified healthcare professional.
      Do not upload identifiable patient data.
    </div>
    """,
    unsafe_allow_html=True,
)


def kaggle_token() -> str | None:
    token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if token:
        return token

    try:
        token = str(st.secrets["KAGGLE_API_TOKEN"]).strip()
    except (KeyError, StreamlitSecretNotFoundError):
        return None

    return token or None


def find_model() -> Path | None:
    if not MODEL_DIR.is_dir():
        return None
    return next(
        (
            path
            for path in MODEL_DIR.rglob("*")
            if path.is_file() and path.name.casefold() == MODEL_FILENAME.casefold()
        ),
        None,
    )


def download_model() -> None:
    token = kaggle_token()
    if not token:
        raise ValueError(
            "Kaggle credentials are missing. Set KAGGLE_API_TOKEN in .env "
            "or Streamlit secrets."
        )

    os.environ["KAGGLE_API_TOKEN"] = token
    from kaggle.api.kaggle_api_extended import KaggleApi

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    api.kernels_output(
        KAGGLE_KERNEL,
        path=str(MODEL_DIR),
        force=True,
        quiet=True,
    )

    if find_model() is None:
        raise FileNotFoundError(
            f"Kaggle output did not contain {MODEL_FILENAME}. "
            "Run the notebook and ensure its output includes the saved model."
        )


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model(model_path: str):
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def prepare_image(image: Image.Image) -> np.ndarray:
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)[np.newaxis, ...] / 255.0


with st.sidebar:
    st.header("Model setup")
    model_path = find_model()
    if model_path:
        st.success(f"Model ready: `{model_path.name}`")
    else:
        st.info("The trained model is not downloaded yet.")
        if st.button("Fetch model from Kaggle", use_container_width=True):
            try:
                with st.spinner("Authenticating with Kaggle and downloading model…"):
                    download_model()
            except (FileNotFoundError, ImportError, OSError, RuntimeError, ValueError) as error:
                st.error("Could not fetch the model.")
                st.caption(f"{type(error).__name__}: {error}")
            else:
                st.success("Model downloaded.")
                st.rerun()

    st.divider()
    st.caption("Model source")
    st.markdown(f"[Kaggle notebook](https://www.kaggle.com/code/{KAGGLE_KERNEL})")
    st.caption("Input size: 128 × 128 RGB")
    st.caption("Uploaded images are processed for this session and are not intentionally saved.")

model = None
if not model_path:
    if kaggle_token():
        st.info("Fetch the trained model from the Kaggle notebook using the sidebar.")
    else:
        st.info(
            "Configure your Kaggle API token in `.env` or Streamlit secrets, "
            "then fetch the model from the sidebar."
        )
else:
    try:
        model = load_model(str(model_path))
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        st.error("The model could not be loaded in this environment.")
        st.caption(f"{type(error).__name__}: {error}")

left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("Upload an MRI image")
    uploaded_file = st.file_uploader(
        "Choose a PNG or JPEG image",
        type=("png", "jpg", "jpeg"),
        help="The image is resized to 128 × 128 pixels and converted to RGB.",
    )
    if uploaded_file:
        try:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded image", use_container_width=True)
        except (OSError, ValueError) as error:
            st.error("This file could not be opened as an image.")
            st.caption(f"{type(error).__name__}: {error}")
            image = None
    else:
        image = None

with right:
    st.subheader("Model output")
    if image is None:
        st.info("Upload an image to view the model output.")
    elif model is None:
        st.info("Fetch or load the trained model before classifying an image.")
    elif st.button("Classify image", type="primary", use_container_width=True):
        try:
            predictions = np.asarray(
                model.predict(prepare_image(image), verbose=0),
                dtype=np.float32,
            )
        except (OSError, RuntimeError, ValueError) as error:
            st.error("The model could not process this image.")
            st.caption(f"{type(error).__name__}: {error}")
        else:
            if predictions.shape != (1, len(CLASS_NAMES)):
                st.error(
                    "The model output does not match the expected four classes."
                )
            elif not np.isfinite(predictions).all():
                st.error("The model returned invalid numeric values.")
            else:
                scores = predictions[0]
                best_index = int(np.argmax(scores))
                st.metric("Model-predicted class", CLASS_NAMES[best_index])
                st.caption(
                    "Scores are model outputs, not calibrated clinical probabilities."
                )
                for label, score in zip(CLASS_NAMES, scores):
                    st.write(f"{label} · {score:.1%}")
                    st.progress(float(np.clip(score, 0.0, 1.0)))
