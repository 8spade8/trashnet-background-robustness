"""Streamlit entry point for the TrashNet research prototype."""
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch

from data.download_data import CLASSES, ROOT
from src.data.audit import read_rows
from src.data.images import alter, base_image, open_view
from src.explain import overlay, predict
from src.models.classifier import WasteClassifier

MODEL_FILE = Path(__file__).with_name("model.json")
LABELS = {"clean": "Original", "pattern": "Patterned background", "shadow_jpeg": "Shadow and JPEG"}


@st.cache_resource(show_spinner="Loading the classifier…")
def classifier() -> tuple[WasteClassifier, dict]:
    state = json.loads(MODEL_FILE.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    model = WasteClassifier(state["architecture"])
    model.head.load_state_dict({key: torch.tensor(values) for key, values in state["head"].items()})
    return model, state


def main() -> None:
    st.set_page_config(page_title="Waste Image Classifier", page_icon="♻️", layout="wide")
    st.title("Waste Image Classifier")
    st.write("Classify a photo of one item and inspect the regions behind the prediction.")
    st.caption("IDS5 research prototype · TrashNet · MobileNetV3-Small")
    if not MODEL_FILE.is_file():
        st.error("Train the proposed model and run python -m src.explain to export the demo head.")
        return

    source = st.radio("Image source", ("Sample", "Upload"), horizontal=True)
    condition = st.radio("Image condition", tuple(LABELS), format_func=LABELS.get, horizontal=True)
    model, state = classifier()
    size = state["size"]
    if source == "Sample":
        examples = {}
        for row in read_rows("test"):
            if (ROOT / row["file"]).exists():
                examples.setdefault(row["label"], row["file"])
        if not examples:
            st.info("Run python -m data.download_data to load the sample images, or upload a photo.")
            return
        expected = st.selectbox("Held-out sample", tuple(examples), format_func=str.capitalize)
        image = open_view(examples[expected], size, condition)
        st.caption(f"Dataset label: {expected}")
    else:
        upload = st.file_uploader("Upload a JPG, PNG, or WebP photo", type=["jpg", "jpeg", "png", "webp"])
        if upload is None:
            return
        try:
            with Image.open(upload) as original:
                if original.width * original.height > 25_000_000:
                    st.error("Choose an image of at most 25 megapixels.")
                    return
                image = alter(base_image(original, size), upload.name, condition)
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            st.error("The image could not be read. Try another JPG, PNG, or WebP.")
            return

    probabilities, elapsed = predict(model, image, state["temperature"])
    index = int(probabilities.argmax())
    result, confidence, latency = st.columns(3)
    result.metric("Prediction", CLASSES[index].capitalize())
    confidence.metric("Calibrated confidence", f"{probabilities[index]:.1%}")
    latency.metric("CPU inference", f"{elapsed:.2f} ms", help="Single forward pass plus score calibration. Excludes image decoding and Grad-CAM.")

    original, explained, scores = st.columns([1, 1, 1.15])
    original.image(image, caption="Model input", use_container_width=True)
    explained.image(overlay(model, image, index), caption="Grad-CAM for the predicted class", use_container_width=True)
    scores.subheader("Class scores")
    for i in probabilities.argsort()[::-1]:
        scores.progress(float(probabilities[i]), text=f"{CLASSES[i].capitalize()} · {probabilities[i]:.1%}")
    st.caption("Research use only. The model assumes one item and six known categories. Confidence can be misleading on unfamiliar images. Follow local rules for waste disposal.")


if __name__ == "__main__":
    main()
