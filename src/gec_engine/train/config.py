"""Typed configuration models for Phase B 3-stage Ettin-68M fine-tuning."""

from __future__ import annotations

__all__ = [
    "ModelTrainConfig",
    "RuntimeTrainConfig",
    "StageTrainConfig",
    "TrainConfig",
    "TrainConfigError",
    "TrainPathsConfig",
    "load_train_config",
]

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TrainConfigError(ValueError):
    """Raised when a training configuration file is missing or invalid."""


class ModelTrainConfig(BaseModel):
    """Ettin-68M backbone and dual-head GECToR hyperparameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    backbone_model: str = "jhu-clsp/ettin-encoder-68m"
    protected_token: str = "<PROTECTED>"
    embedding_pad_multiple: int = Field(default=64, ge=1)
    max_seq_len: int = Field(default=128, ge=16, le=512)
    tag_vocab_size: int = Field(default=5000, ge=256, le=10000)
    dropout: float = Field(default=0.1, ge=0.0, le=0.5)
    detect_loss_weight: float = Field(default=1.0, gt=0.0)
    label_smoothing: float = Field(default=0.05, ge=0.0, le=0.2)


class TrainPathsConfig(BaseModel):
    """Data and checkpoint directories."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shards_dir: Path = Path("data/shards")
    vocab_dir: Path = Path("data/vocab")
    output_dir: Path = Path("checkpoints/ettin_68m_track_a")


class RuntimeTrainConfig(BaseModel):
    """Hardware-agnostic runtime, optimizer, and checkpointing controls."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = Field(default=42, ge=0)
    micro_batch_size: int = Field(default=64, ge=1)
    num_workers: int = Field(default=2, ge=0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    save_every_steps: int = Field(default=2500, ge=1)
    eval_every_steps: int = Field(default=2500, ge=1)
    save_total_limit: int = Field(default=2, ge=1)
    log_every_steps: int = Field(default=100, ge=1)


class StageTrainConfig(BaseModel):
    """Hyperparameters for a single curriculum stage."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    data_stage: Literal["stage1", "stage2", "stage3", "stage3_v2"] = "stage1"
    freeze_encoder: bool = False
    epochs: int = Field(default=1, ge=1)
    effective_batch_size: int = Field(default=256, ge=1)
    learning_rate: float = Field(default=4e-5, gt=0.0)
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    lr_scheduler: Literal["constant_with_warmup", "cosine", "linear"] = "cosine"


class TrainConfig(BaseModel):
    """Complete validated configuration for 3-stage GECToR fine-tuning."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: ModelTrainConfig = Field(default_factory=ModelTrainConfig)
    paths: TrainPathsConfig = Field(default_factory=TrainPathsConfig)
    runtime: RuntimeTrainConfig = Field(default_factory=RuntimeTrainConfig)
    stage0_cold_start: StageTrainConfig = Field(default_factory=StageTrainConfig)
    stage1_synthetic: StageTrainConfig = Field(default_factory=StageTrainConfig)
    stage2_clean_room: StageTrainConfig = Field(default_factory=StageTrainConfig)
    stage3_polish: StageTrainConfig = Field(default_factory=StageTrainConfig)


def load_train_config(config_path: Path) -> TrainConfig:
    """Load and validate a TOML training configuration file.

    Args:
        config_path: Path to the TOML file.

    Returns:
        Validated ``TrainConfig`` instance.

    Raises:
        TrainConfigError: If the file does not exist or fails parsing.
    """
    if not config_path.is_file():
        msg = f"Training config not found: {config_path}"
        raise TrainConfigError(msg)
    try:
        parsed = tomllib.loads(config_path.read_bytes().decode("utf-8"))
        return TrainConfig.model_validate(parsed)
    except Exception as exc:
        msg = f"Failed to parse training config {config_path}: {exc}"
        raise TrainConfigError(msg) from exc
