"""Typed configuration models for Track A GEC data preparation."""

__all__ = [
    "ConfigError",
    "EvalSlotConfig",
    "HygieneConfig",
    "PathsConfig",
    "PipelineConfig",
    "ProjectConfig",
    "Stage1Config",
    "Stage2Config",
    "Stage3Config",
    "load_config",
]

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ConfigError(ValueError):
    """Raised when a pipeline configuration file is missing or invalid."""


class ProjectConfig(BaseModel):
    """Top-level model and tokenizer settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    track: Literal["track_a_commercial"] = "track_a_commercial"
    seed: int = Field(default=42, ge=0)
    backbone_model: str = "jhu-clsp/ettin-encoder-68m"
    protected_token: str = "<PROTECTED>"
    embedding_pad_multiple: int = Field(default=64, ge=1)
    max_seq_len: int = Field(default=128, ge=16, le=512)
    tag_vocab_size: int = Field(default=5000, ge=256, le=10000)


class PathsConfig(BaseModel):
    """Workspace-relative or absolute paths for dataset staging."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_dir: Path = Path("data/raw")
    staged_dir: Path = Path("data/staged")
    shards_dir: Path = Path("data/shards")
    vocab_dir: Path = Path("data/vocab")
    eval_dir: Path = Path("data/eval")


class HygieneConfig(BaseModel):
    """Mandatory SPEC-WG-GEC-001 Rev 0.2.0 data hygiene thresholds."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_chars: int = Field(default=5, ge=1)
    max_chars: int = Field(default=4096, ge=64, le=8192)
    min_tokens: int = Field(default=2, ge=1)
    max_tokens: int = Field(default=96, ge=8, le=256)
    min_word_edits: int = Field(default=1, ge=0)
    max_word_edits: int = Field(default=3, ge=1)
    max_char_edit_ratio: float = Field(default=0.25, gt=0.0, le=1.0)
    min_cosine_similarity: float = Field(default=0.50, ge=0.0, le=1.0)
    drop_all_lower: bool = True
    drop_all_upper: bool = True

    @model_validator(mode="after")
    def _validate_bounds(self) -> HygieneConfig:
        if self.min_chars > self.max_chars:
            msg = "min_chars must be <= max_chars"
            raise ValueError(msg)
        if self.min_tokens > self.max_tokens:
            msg = "min_tokens must be <= max_tokens"
            raise ValueError(msg)
        if self.min_word_edits > self.max_word_edits:
            msg = "min_word_edits must be <= max_word_edits"
            raise ValueError(msg)
        return self


class Stage1Config(BaseModel):
    """Stage I synthetic pre-training corpus (C4_200M)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    hf_repo: str = "liweili/c4_200m"
    target_rows: int = Field(default=5_000_000, ge=1)
    shard_rows: int = Field(default=250_000, ge=1)
    val_rows: int = Field(default=5_000, ge=0)


class Stage2Config(BaseModel):
    """Stage II clean-room permissive prose with synthetic corruptions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    hf_repo: str = "HuggingFaceFW/fineweb-edu"
    hf_subset: str = "sample-10BT"
    target_rows: int = Field(default=500_000, ge=1)
    shard_rows: int = Field(default=100_000, ge=1)
    val_rows: int = Field(default=2_500, ge=0)
    protected_injection_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    max_corruptions_per_sentence: int = Field(default=3, ge=1, le=6)


class Stage3Config(BaseModel):
    """Stage III mixed minimal-edit polish (errorful + clean identity)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    target_rows: int = Field(default=80_000, ge=1)
    shard_rows: int = Field(default=40_000, ge=1)
    val_rows: int = Field(default=2_500, ge=0)
    identity_ratio: float = Field(default=0.40, ge=0.0, le=1.0)
    protected_injection_rate: float = Field(default=0.15, ge=0.0, le=1.0)
    max_corruptions_per_sentence: int = Field(default=2, ge=1, le=4)


class EvalSlotConfig(BaseModel):
    """Reserved ingestion slot for SPEC-WG-EVAL-001 (6,000 rows)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_rows: int = Field(default=6_000, ge=2)
    cal_val_rows: int = Field(default=3_000, ge=1)
    locked_test_rows: int = Field(default=3_000, ge=1)

    @model_validator(mode="after")
    def _validate_split_sum(self) -> EvalSlotConfig:
        if self.cal_val_rows + self.locked_test_rows != self.expected_rows:
            msg = "cal_val_rows + locked_test_rows must equal expected_rows"
            raise ValueError(msg)
        return self


class PipelineConfig(BaseModel):
    """Complete validated configuration for Track A data preparation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    hygiene: HygieneConfig = Field(default_factory=HygieneConfig)
    stage1_c4_200m: Stage1Config = Field(default_factory=Stage1Config)
    stage2_clean_room: Stage2Config = Field(default_factory=Stage2Config)
    stage3_polish: Stage3Config = Field(default_factory=Stage3Config)
    eval_slot: EvalSlotConfig = Field(default_factory=EvalSlotConfig)


def load_config(config_path: Path) -> PipelineConfig:
    """Load and validate a TOML pipeline configuration file.

    Args:
        config_path: Path to the TOML configuration file.

    Returns:
        Validated ``PipelineConfig`` instance.

    Raises:
        ConfigError: If the file does not exist or fails TOML/schema parsing.
    """
    if not config_path.is_file():
        msg = f"Configuration file not found: {config_path}"
        raise ConfigError(msg)
    try:
        raw_bytes = config_path.read_bytes()
        parsed = tomllib.loads(raw_bytes.decode("utf-8"))
        return PipelineConfig.model_validate(parsed)
    except Exception as exc:
        msg = f"Failed to parse configuration {config_path}: {exc}"
        raise ConfigError(msg) from exc
