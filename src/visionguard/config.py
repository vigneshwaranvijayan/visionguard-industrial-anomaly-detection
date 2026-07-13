from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ModelConfig:
    backbone: str = "resnet18"
    pretrained: bool = True
    image_size: int = 256
    batch_size: int = 8
    coreset_ratio: float = 0.10
    max_memory_patches: int = 2500
    coreset_strategy: str = "random"
    embedding_layers: list[str] = field(default_factory=lambda: ["layer2", "layer3"])
    score_quantile: float = 0.995
    seed: int = 42

    def validate(self) -> None:
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32")
        if not 0 < self.coreset_ratio <= 1:
            raise ValueError("coreset_ratio must be in (0, 1]")
        if self.max_memory_patches < 1:
            raise ValueError("max_memory_patches must be positive")
        if self.coreset_strategy not in {"random", "greedy"}:
            raise ValueError("coreset_strategy must be 'random' or 'greedy'")
        if not 0.5 < self.score_quantile < 1:
            raise ValueError("score_quantile must be in (0.5, 1)")


@dataclass(slots=True)
class QualityConfig:
    min_brightness: float = 25.0
    max_brightness: float = 235.0
    min_contrast: float = 12.0
    min_sharpness: float = 8.0
    max_dark_fraction: float = 0.75
    max_bright_fraction: float = 0.75


@dataclass(slots=True)
class DecisionConfig:
    inspect_multiplier: float = 1.0
    reject_multiplier: float = 1.35
    mask_multiplier: float = 1.0

    def validate(self) -> None:
        if self.inspect_multiplier <= 0:
            raise ValueError("inspect_multiplier must be positive")
        if self.reject_multiplier < self.inspect_multiplier:
            raise ValueError("reject_multiplier must be >= inspect_multiplier")
        if self.mask_multiplier <= 0:
            raise ValueError("mask_multiplier must be positive")


@dataclass(slots=True)
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)

    def validate(self) -> None:
        self.model.validate()
        self.decision.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None) -> AppConfig:
    if path is None:
        config = AppConfig()
        config.validate()
        return config

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    config = AppConfig(
        model=ModelConfig(**raw.get("model", {})),
        quality=QualityConfig(**raw.get("quality", {})),
        decision=DecisionConfig(**raw.get("decision", {})),
    )
    config.validate()
    return config


def config_from_dict(raw: dict[str, Any]) -> AppConfig:
    config = AppConfig(
        model=ModelConfig(**raw.get("model", {})),
        quality=QualityConfig(**raw.get("quality", {})),
        decision=DecisionConfig(**raw.get("decision", {})),
    )
    config.validate()
    return config
