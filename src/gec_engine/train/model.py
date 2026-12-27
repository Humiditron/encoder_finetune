"""Ettin-68M bidirectional encoder with FP32 dual GECToR edit & detect heads."""

from __future__ import annotations

__all__ = [
    "EttinGECToR",
    "GECToROutput",
    "prepare_ettin_tokenizer",
]

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from gec_engine.train import IGNORE_INDEX
from gec_engine.train.config import ModelTrainConfig

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class GECToROutput:
    """Dual-head logits and optional joint training loss."""

    tag_logits: Tensor
    detect_logits: Tensor
    loss: Tensor | None = None
    tag_loss: Tensor | None = None
    detect_loss: Tensor | None = None


def prepare_ettin_tokenizer(
    model_name: str,
    *,
    protected_token: str = "<PROTECTED>",
    pad_multiple: int = 64,
) -> tuple[Any, int]:
    """Load Ettin tokenizer, register ``<PROTECTED>``, and return padded vocab size.

    Args:
        model_name: Hugging Face model identifier.
        protected_token: Atomic sentinel token string.
        pad_multiple: SIMD embedding alignment multiple (default 64).

    Returns:
        Tuple of ``(tokenizer, padded_embedding_size)``.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({"additional_special_tokens": [protected_token]})
    padded_size = math.ceil(len(tokenizer) / pad_multiple) * pad_multiple
    return tokenizer, padded_size


class EttinGECToR(nn.Module):
    """Ettin-68M encoder paired with FP32 edit-tagging and error-detection heads."""

    def __init__(
        self,
        config: ModelTrainConfig,
        *,
        padded_vocab_size: int,
        eager_attention: bool = False,
    ) -> None:
        """Initialize the backbone and dual linear heads.

        Args:
            config: Validated ``ModelTrainConfig``.
            padded_vocab_size: Embedding table size padded to a multiple of 64.
            eager_attention: Set True for ONNX export safety (disables SDPA).
        """
        super().__init__()
        self.model_config = config
        self.padded_vocab_size = padded_vocab_size

        hf_cfg = AutoConfig.from_pretrained(config.backbone_model)
        if hasattr(hf_cfg, "reference_compile"):
            hf_cfg.reference_compile = False
        if eager_attention:
            hf_cfg._attn_implementation = "eager"

        self.encoder = AutoModel.from_pretrained(
            config.backbone_model,
            config=hf_cfg,
        )
        self.encoder.resize_token_embeddings(padded_vocab_size)

        hidden_size = int(hf_cfg.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.tag_proj = nn.Linear(hidden_size, config.tag_vocab_size)
        self.detect_proj = nn.Linear(hidden_size, 2)

        self._tag_loss_fn = nn.CrossEntropyLoss(
            ignore_index=IGNORE_INDEX,
            label_smoothing=config.label_smoothing,
        )
        self._detect_loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    def freeze_encoder(self) -> None:
        """Freeze encoder parameters for Stage 0 cold-start head warmup."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def unfreeze_encoder(self) -> None:
        """Unfreeze all encoder parameters for Stages I-III fine-tuning."""
        for param in self.encoder.parameters():
            param.requires_grad = True

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        *,
        tag_labels: Tensor | None = None,
        detect_labels: Tensor | None = None,
    ) -> GECToROutput:
        """Run encoder + FP32 dual heads and compute joint loss when labels exist.

        Args:
            input_ids: Subword token IDs ``(B, L)``.
            attention_mask: Attention mask ``(B, L)``.
            tag_labels: Optional edit-tag IDs ``(B, L)`` with ``-100`` masks.
            detect_labels: Optional binary detect IDs ``(B, L)`` with ``-100`` masks.

        Returns:
            ``GECToROutput`` containing FP32 logits and optional joint loss.
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Keep classification projections in FP32 even during BF16/FP16 autocast.
        hidden = self.dropout(outputs.last_hidden_state).float()
        tag_logits = self.tag_proj(hidden)
        detect_logits = self.detect_proj(hidden)

        if tag_labels is None or detect_labels is None:
            return GECToROutput(tag_logits=tag_logits, detect_logits=detect_logits)

        tag_loss = self._tag_loss_fn(
            tag_logits.reshape(-1, self.model_config.tag_vocab_size),
            tag_labels.reshape(-1),
        )
        detect_loss = self._detect_loss_fn(
            detect_logits.reshape(-1, 2),
            detect_labels.reshape(-1),
        )
        total_loss = tag_loss + (self.model_config.detect_loss_weight * detect_loss)
        return GECToROutput(
            tag_logits=tag_logits,
            detect_logits=detect_logits,
            loss=total_loss,
            tag_loss=tag_loss,
            detect_loss=detect_loss,
        )

    def save_checkpoint(self, output_dir: Path, tokenizer: Any) -> Path:
        """Persist model weights, metadata JSON, and tokenizer to ``output_dir``."""
        output_dir.mkdir(parents=True, exist_ok=True)
        weights_path = output_dir / "model.pt"
        torch.save(self.state_dict(), weights_path)
        meta = {
            "model_config": self.model_config.model_dump(),
            "padded_vocab_size": self.padded_vocab_size,
        }
        (output_dir / "gec_config.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        tokenizer.save_pretrained(str(output_dir))
        return weights_path

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: Path,
        *,
        eager_attention: bool = False,
        map_location: str = "cpu",
    ) -> EttinGECToR:
        """Restore a saved ``EttinGECToR`` checkpoint from disk."""
        meta = json.loads((checkpoint_dir / "gec_config.json").read_text("utf-8"))
        cfg = ModelTrainConfig.model_validate(meta["model_config"])
        model = cls(
            cfg,
            padded_vocab_size=int(meta["padded_vocab_size"]),
            eager_attention=eager_attention,
        )
        state = torch.load(
            checkpoint_dir / "model.pt",
            map_location=map_location,
            weights_only=True,
        )
        model.load_state_dict(state)
        return model
