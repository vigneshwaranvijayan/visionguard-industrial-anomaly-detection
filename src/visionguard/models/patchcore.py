from __future__ import annotations

import math
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from visionguard.config import ModelConfig
from visionguard.models.features import build_feature_extractor, combine_feature_maps


class _ImageDataset(Dataset[torch.Tensor]):
    def __init__(self, images: list[Image.Image], transform: v2.Compose) -> None:
        self.images = images
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.transform(self.images[index])


def _build_transform(image_size: int) -> v2.Compose:
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def _random_coreset(features: torch.Tensor, count: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(features.shape[0], generator=generator)[:count]
    return features[indices]


def _greedy_coreset(features: torch.Tensor, count: int, seed: int) -> torch.Tensor:
    if count >= features.shape[0]:
        return features
    generator = torch.Generator().manual_seed(seed)
    projection_dim = min(64, features.shape[1])
    projection = torch.randn(
        features.shape[1], projection_dim, generator=generator, dtype=features.dtype
    ) / math.sqrt(projection_dim)
    projected = F.normalize(features @ projection, dim=1)
    first = int(torch.randint(0, projected.shape[0], (1,), generator=generator).item())
    selected = [first]
    min_distances = torch.sum((projected - projected[first]) ** 2, dim=1)
    for _ in range(1, count):
        next_index = int(torch.argmax(min_distances).item())
        selected.append(next_index)
        candidate_distances = torch.sum((projected - projected[next_index]) ** 2, dim=1)
        min_distances = torch.minimum(min_distances, candidate_distances)
    return features[torch.tensor(selected, dtype=torch.long)]


class PatchCoreDetector:
    """PatchCore-style normal-only visual anomaly detector.

    This MVP extracts multi-scale CNN patch embeddings, stores a representative
    normal-memory bank, and scores test patches by nearest-neighbour distance.
    """

    def __init__(self, config: ModelConfig, device: str | None = None) -> None:
        config.validate()
        self.config = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.transform = _build_transform(config.image_size)
        self.extractor = build_feature_extractor(
            backbone=config.backbone,
            pretrained=config.pretrained,
            embedding_layers=config.embedding_layers,
        ).to(self.device)
        self.memory_bank: torch.Tensor | None = None
        self.threshold: float | None = None
        self.normal_score_median: float = 0.0
        self.normal_score_scale: float = 1.0

    @property
    def is_fitted(self) -> bool:
        return self.memory_bank is not None and self.threshold is not None

    @torch.inference_mode()
    def _embed_batch(self, batch: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        outputs = self.extractor(batch.to(self.device))
        feature_map = combine_feature_maps(outputs)
        batch_size, channels, height, width = feature_map.shape
        patches = feature_map.permute(0, 2, 3, 1).reshape(batch_size, height * width, channels)
        return patches.cpu(), (height, width)

    def _collect_embeddings(self, images: list[Image.Image]) -> torch.Tensor:
        dataset = _ImageDataset(images, self.transform)
        loader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=0,
        )
        all_embeddings: list[torch.Tensor] = []
        for batch in loader:
            embeddings, _ = self._embed_batch(batch)
            all_embeddings.append(embeddings.reshape(-1, embeddings.shape[-1]))
        return torch.cat(all_embeddings, dim=0)

    def fit(self, images: Iterable[Image.Image]) -> dict[str, float | int]:
        image_list = [image.convert("RGB") for image in images]
        if len(image_list) < 2:
            raise ValueError("At least two normal training images are required")

        embeddings = self._collect_embeddings(image_list)
        requested = max(1, int(round(embeddings.shape[0] * self.config.coreset_ratio)))
        count = min(requested, self.config.max_memory_patches, embeddings.shape[0])
        if self.config.coreset_strategy == "greedy":
            memory = _greedy_coreset(embeddings, count=count, seed=self.config.seed)
        else:
            memory = _random_coreset(embeddings, count=count, seed=self.config.seed)
        self.memory_bank = F.normalize(memory.float(), dim=1).contiguous()

        training_scores = [self._raw_predict(image)[0] for image in image_list]
        scores = np.asarray(training_scores, dtype=np.float64)
        self.threshold = float(np.quantile(scores, self.config.score_quantile))
        self.normal_score_median = float(np.median(scores))
        mad = float(np.median(np.abs(scores - self.normal_score_median)))
        self.normal_score_scale = max(1.4826 * mad, float(np.std(scores)), 1e-6)
        return {
            "training_images": len(image_list),
            "candidate_patches": int(embeddings.shape[0]),
            "memory_patches": int(self.memory_bank.shape[0]),
            "threshold": self.threshold,
            "normal_score_median": self.normal_score_median,
            "normal_score_scale": self.normal_score_scale,
        }

    def _nearest_distances(self, patches: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor:
        if self.memory_bank is None:
            raise RuntimeError("Detector is not fitted")
        memory = self.memory_bank
        distances: list[torch.Tensor] = []
        for start in range(0, patches.shape[0], chunk_size):
            chunk = patches[start : start + chunk_size]
            # Embeddings are L2-normalised, so cosine distance is cheap and stable.
            similarity = chunk @ memory.T
            distances.append(1.0 - similarity.max(dim=1).values)
        return torch.cat(distances)

    def _raw_predict(self, image: Image.Image) -> tuple[float, np.ndarray]:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0)
        patches, spatial_shape = self._embed_batch(tensor)
        distances = self._nearest_distances(patches[0])
        patch_map = distances.reshape(1, 1, *spatial_shape)
        heatmap = F.interpolate(
            patch_map,
            size=(image.height, image.width),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        score = float(torch.quantile(distances, 0.99).item())
        return score, heatmap.numpy().astype(np.float32)

    def predict(self, image: Image.Image) -> tuple[float, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Detector must be fitted before prediction")
        return self._raw_predict(image)

    def normalised_score(self, raw_score: float) -> float:
        return float((raw_score - self.normal_score_median) / self.normal_score_scale)

    def save(self, path: str | Path) -> None:
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted detector")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "format_version": 1,
                "config": asdict(self.config),
                "extractor_state_dict": {
                    key: value.detach().cpu()
                    for key, value in self.extractor.state_dict().items()
                },
                "memory_bank": self.memory_bank,
                "threshold": self.threshold,
                "normal_score_median": self.normal_score_median,
                "normal_score_scale": self.normal_score_scale,
            },
            destination,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "PatchCoreDetector":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        artifact_config = ModelConfig(**payload["config"])
        build_config = replace(artifact_config, pretrained=False)
        detector = cls(build_config, device=device)
        if "extractor_state_dict" in payload:
            detector.extractor.load_state_dict(payload["extractor_state_dict"], strict=True)
        elif artifact_config.pretrained:
            raise ValueError(
                "Legacy artifact does not contain extractor weights. Retrain and save it with "
                "VisionGuard 0.1.0 or load it in an environment with cached pretrained weights."
            )
        detector.config = artifact_config
        detector.memory_bank = payload["memory_bank"].float().contiguous()
        detector.threshold = float(payload["threshold"])
        detector.normal_score_median = float(payload.get("normal_score_median", 0.0))
        detector.normal_score_scale = float(payload.get("normal_score_scale", 1.0))
        return detector
