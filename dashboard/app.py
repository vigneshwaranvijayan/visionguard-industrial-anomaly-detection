from __future__ import annotations

import os

import streamlit as st
from PIL import Image

from visionguard.config import load_config
from visionguard.inference import InspectionService
from visionguard.models import PatchCoreDetector

st.set_page_config(page_title="VisionGuard", layout="wide")
st.title("VisionGuard Industrial Inspection")

model_path = st.sidebar.text_input(
    "Model artifact", os.getenv("VISIONGUARD_MODEL_PATH", "artifacts/patchcore.pt")
)
config_path = st.sidebar.text_input(
    "Configuration", os.getenv("VISIONGUARD_CONFIG_PATH", "configs/mvp.yaml")
)


@st.cache_resource
def load_service(model: str, config: str) -> InspectionService:
    app_config = load_config(config)
    detector = PatchCoreDetector.load(model)
    return InspectionService(detector, app_config)


uploaded = st.file_uploader("Upload a product image", type=["png", "jpg", "jpeg", "bmp", "webp"])
if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    try:
        service = load_service(model_path, config_path)
        result = service.inspect(image)
    except Exception as exc:
        st.error(str(exc))
    else:
        metric_columns = st.columns(4)
        metric_columns[0].metric("Decision", result.decision.upper())
        metric_columns[1].metric("Score", f"{result.anomaly_score:.5f}")
        metric_columns[2].metric("Threshold", f"{result.threshold:.5f}")
        metric_columns[3].metric("Latency", f"{result.latency_ms:.1f} ms")
        image_columns = st.columns(2)
        image_columns[0].image(image, caption="Input", use_container_width=True)
        if result.overlay is not None:
            image_columns[1].image(
                result.overlay, caption="Anomaly overlay", use_container_width=True
            )
        st.subheader("Image quality")
        st.json(result.quality.to_dict())
        st.subheader("Detected regions")
        st.json([region.to_dict() for region in result.regions])
