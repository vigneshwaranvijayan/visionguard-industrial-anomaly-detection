from __future__ import annotations

import base64
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from visionguard.api.schemas import PredictionResponse
from visionguard.config import load_config
from visionguard.inference import InspectionService
from visionguard.models import PatchCoreDetector
from visionguard.runtime import configure_torch_runtime


def _encode_png(array: np.ndarray) -> str:
    if array.ndim == 2:
        image = Image.fromarray(np.clip(array * 255.0, 0, 255).astype(np.uint8), mode="L")
    else:
        image = Image.fromarray(array.astype(np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def create_app(
    model_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> FastAPI:
    resolved_model_path = Path(
        model_path or os.getenv("VISIONGUARD_MODEL_PATH", "artifacts/patchcore.pt")
    )
    resolved_config_path = config_path or os.getenv("VISIONGUARD_CONFIG_PATH", "configs/mvp.yaml")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_torch_runtime()
        if not resolved_model_path.exists():
            app.state.service = None
            app.state.load_error = f"Model artifact not found: {resolved_model_path}"
        else:
            config = load_config(resolved_config_path)
            detector = PatchCoreDetector.load(resolved_model_path)
            app.state.service = InspectionService(detector, config)
            app.state.load_error = None
        yield

    app = FastAPI(
        title="VisionGuard API",
        version="0.1.0",
        description="Industrial visual anomaly detection inference service",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> dict[str, str | bool | None]:
        ready = app.state.service is not None
        return {
            "status": "ready" if ready else "not_ready",
            "model_loaded": ready,
            "error": app.state.load_error,
        }

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(
        image: UploadFile = File(...),
        include_images: bool = Query(default=True),
    ) -> dict:
        if app.state.service is None:
            raise HTTPException(status_code=503, detail=app.state.load_error)
        try:
            payload = await image.read()
            pil_image = Image.open(io.BytesIO(payload)).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=400, detail="Uploaded file is not a valid image"
            ) from exc
        result = app.state.service.inspect(pil_image)
        response = result.to_dict()
        if include_images and result.heatmap is not None and result.overlay is not None:
            response["heatmap_png_base64"] = _encode_png(result.heatmap)
            response["overlay_png_base64"] = _encode_png(result.overlay)
        else:
            response["heatmap_png_base64"] = None
            response["overlay_png_base64"] = None
        return response

    return app


app = create_app()
