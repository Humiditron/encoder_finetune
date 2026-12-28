"""3-stage GECToR training orchestrator for Colab T4/L4/A100 and local GPUs."""

from __future__ import annotations

__all__ = [
    "StageRunSummary",
    "evaluate_model",
    "run_curriculum",
]

import json
import math
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.data import DataLoader, IterableDataset
from transformers import (
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from gec_engine.train.dataset import (
    DatasetOptions,
    GECDataCollator,
    ParquetGECDataset,
    count_shard_rows,
)
from gec_engine.train.metrics import EditMetricAccumulator, EditMetrics
from gec_engine.train.model import EttinGECToR, prepare_ettin_tokenizer

if TYPE_CHECKING:
    from gec_engine.train.config import StageTrainConfig, TrainConfig


class _TorchIterableWrapper(IterableDataset):  # type: ignore[type-arg]
    """Thin ``torch.utils.data.IterableDataset`` wrapper around ``ParquetGECDataset``."""

    def __init__(self, inner: ParquetGECDataset) -> None:
        super().__init__()
        self.inner = inner

    def __iter__(self) -> Any:
        return iter(self.inner)


@dataclass(frozen=True, slots=True)
class StageRunSummary:
    """Empirical metrics recorded at the end of a curriculum stage."""

    stage_name: str
    optimizer_steps: int
    best_val_f05: float
    best_val_precision: float
    best_val_recall: float
    best_clean_fp_rate: float
    elapsed_sec: float
    best_checkpoint_dir: str


@dataclass(slots=True)
class _StageContext:
    """Mutable runtime state for a single curriculum stage."""

    stage_name: str
    stage_dir: Path
    best_dir: Path
    device: torch.device
    amp_dtype: torch.dtype
    use_amp: bool
    grad_accum: int
    total_steps: int
    scaler: torch.amp.GradScaler
    optimizer: torch.optim.Optimizer
    scheduler: Any
    trainable_params: list[torch.nn.Parameter]
    val_loader: DataLoader[Any] | None
    best_metrics: EditMetrics
    opt_step: int = 0
    accum_count: int = 0
    running_loss: float = 0.0
    t_start: float = 0.0


def _select_device_and_dtype() -> tuple[torch.device, torch.dtype, bool]:
    """Choose CUDA BF16 (L4/A100), CUDA FP16+GradScaler (T4), or CPU FP32."""
    if not torch.cuda.is_available():
        return torch.device("cpu"), torch.float32, False
    if torch.cuda.is_bf16_supported():
        return torch.device("cuda"), torch.bfloat16, False
    return torch.device("cuda"), torch.float16, True


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    stage_cfg: StageTrainConfig,
    total_steps: int,
) -> Any:
    """Create the configured learning-rate schedule."""
    warmup_steps = max(1, int(total_steps * stage_cfg.warmup_ratio))
    if stage_cfg.lr_scheduler == "constant_with_warmup":
        return get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps)
    if stage_cfg.lr_scheduler == "linear":
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )
    return get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )


def _prune_rolling_checkpoints(stage_dir: Path, *, limit: int) -> None:
    """Keep only the newest ``limit`` step checkpoints to protect Drive quota."""
    step_dirs = sorted(
        (p for p in stage_dir.glob("step-*") if p.is_dir()),
        key=lambda p: int(p.name.removeprefix("step-")),
    )
    for stale in step_dirs[:-limit]:
        shutil.rmtree(stale, ignore_errors=True)


@torch.no_grad()
def evaluate_model(
    model: EttinGECToR,
    val_loader: DataLoader[Any],
    device: torch.device,
    *,
    amp_dtype: torch.dtype,
) -> EditMetrics:
    """Evaluate token-level Precision, Recall, F0.5, and clean-prose FP rate."""
    model.eval()
    acc = EditMetricAccumulator(keep_tag_id=0)
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = out.tag_logits.argmax(dim=-1).cpu().tolist()
        golds = batch["tag_labels"].tolist()
        acc.update_batch(preds, golds)

    model.train()
    return acc.compute()


def _maybe_log_eval_and_save(
    model: EttinGECToR,
    tokenizer: Any,
    *,
    config: TrainConfig,
    ctx: _StageContext,
) -> None:
    """Handle periodic logging, validation F0.5 tracking, and rolling saves."""
    rt = config.runtime
    if ctx.opt_step % rt.log_every_steps == 0:
        avg_loss = ctx.running_loss / rt.log_every_steps
        lr_now = ctx.scheduler.get_last_lr()[0]
        elapsed = time.monotonic() - ctx.t_start
        print(
            f"[{ctx.stage_name}] step={ctx.opt_step}/{ctx.total_steps} "
            f"loss={avg_loss:.4f} lr={lr_now:.2e} elapsed={elapsed:.0f}s",
            flush=True,
        )
        ctx.running_loss = 0.0

    if ctx.val_loader is not None and ctx.opt_step % rt.eval_every_steps == 0:
        metrics = evaluate_model(
            model, ctx.val_loader, ctx.device, amp_dtype=ctx.amp_dtype
        )
        print(
            f"[{ctx.stage_name}] EVAL step={ctx.opt_step} "
            f"F0.5={metrics.f05:.4f} P={metrics.precision:.4f} "
            f"R={metrics.recall:.4f} clean_fp={metrics.clean_sentence_fp_rate:.4f}",
            flush=True,
        )
        if metrics.f05 > ctx.best_metrics.f05:
            ctx.best_metrics = metrics
            model.save_checkpoint(ctx.best_dir, tokenizer)

    if ctx.opt_step % rt.save_every_steps == 0:
        model.save_checkpoint(ctx.stage_dir / f"step-{ctx.opt_step}", tokenizer)
        _prune_rolling_checkpoints(ctx.stage_dir, limit=rt.save_total_limit)


def _train_step_batch(
    model: EttinGECToR,
    batch: dict[str, torch.Tensor],
    *,
    config: TrainConfig,
    ctx: _StageContext,
) -> bool:
    """Run forward/backward on one micro-batch; return True if optimizer stepped."""
    input_ids = batch["input_ids"].to(ctx.device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(ctx.device, non_blocking=True)
    tag_labels = batch["tag_labels"].to(ctx.device, non_blocking=True)
    detect_labels = batch["detect_labels"].to(ctx.device, non_blocking=True)

    with torch.autocast(
        device_type=ctx.device.type, dtype=ctx.amp_dtype, enabled=ctx.use_amp
    ):
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            tag_labels=tag_labels,
            detect_labels=detect_labels,
        )
        if out.loss is None:
            msg = "Model returned None loss during training step"
            raise RuntimeError(msg)
        loss = out.loss / ctx.grad_accum

    ctx.scaler.scale(loss).backward()
    ctx.running_loss += float(loss.detach().cpu())
    ctx.accum_count += 1
    if ctx.accum_count < ctx.grad_accum:
        return False

    ctx.scaler.unscale_(ctx.optimizer)
    torch.nn.utils.clip_grad_norm_(
        ctx.trainable_params, config.runtime.max_grad_norm
    )
    ctx.scaler.step(ctx.optimizer)
    ctx.scaler.update()
    ctx.scheduler.step()
    ctx.optimizer.zero_grad(set_to_none=True)
    ctx.opt_step += 1
    ctx.accum_count = 0
    return True


def _run_single_stage(
    model: EttinGECToR,
    tokenizer: Any,
    config: TrainConfig,
    *,
    stage_name: str,
    stage_cfg: StageTrainConfig,
) -> StageRunSummary:
    """Execute one curriculum stage with gradient accumulation and rolling saves."""
    device, amp_dtype, use_scaler = _select_device_and_dtype()
    if stage_cfg.freeze_encoder:
        model.freeze_encoder()
    else:
        model.unfreeze_encoder()

    stage_root = config.paths.shards_dir / stage_cfg.data_stage
    train_shards = sorted((stage_root / "train").glob("*.parquet"))
    val_shards = sorted((stage_root / "val").glob("*.parquet"))
    if not train_shards:
        msg = f"No train Parquet shards found for {stage_cfg.data_stage}"
        raise FileNotFoundError(msg)

    train_rows = count_shard_rows(train_shards)
    micro_bs = min(config.runtime.micro_batch_size, stage_cfg.effective_batch_size)
    grad_accum = max(1, math.ceil(stage_cfg.effective_batch_size / micro_bs))
    total_steps = max(1, math.ceil(train_rows / (micro_bs * grad_accum))) * stage_cfg.epochs

    collator = GECDataCollator(pad_token_id=int(tokenizer.pad_token_id or 0))
    train_ds = ParquetGECDataset(
        train_shards,
        tokenizer,
        options=DatasetOptions(
            max_seq_len=config.model.max_seq_len,
            shuffle=True,
            seed=config.runtime.seed,
        ),
    )
    val_loader: DataLoader[Any] | None = (
        DataLoader(
            _TorchIterableWrapper(
                ParquetGECDataset(
                    val_shards,
                    tokenizer,
                    options=DatasetOptions(
                        max_seq_len=config.model.max_seq_len,
                        shuffle=False,
                        seed=config.runtime.seed,
                    ),
                )
            ),
            batch_size=micro_bs,
            num_workers=0,
            collate_fn=collator,
        )
        if val_shards
        else None
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=stage_cfg.learning_rate,
        weight_decay=config.runtime.weight_decay,
        fused=(device.type == "cuda"),
    )
    stage_dir = config.paths.output_dir / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    ctx = _StageContext(
        stage_name=stage_name,
        stage_dir=stage_dir,
        best_dir=stage_dir / "best",
        device=device,
        amp_dtype=amp_dtype,
        use_amp=(device.type == "cuda" and amp_dtype != torch.float32),
        grad_accum=grad_accum,
        total_steps=total_steps,
        scaler=torch.amp.GradScaler("cuda", enabled=use_scaler),
        optimizer=optimizer,
        scheduler=_build_scheduler(optimizer, stage_cfg, total_steps),
        trainable_params=trainable_params,
        val_loader=val_loader,
        best_metrics=EditMetrics(0.0, 0.0, -1.0, 0, 0, 0, 1.0),
        t_start=time.monotonic(),
    )

    print(
        f"\n=== [{stage_name}] rows={train_rows:,} epochs={stage_cfg.epochs} "
        f"micro_bs={micro_bs} accum={grad_accum} total_steps={total_steps:,} "
        f"lr={stage_cfg.learning_rate} dtype={amp_dtype} ===",
        flush=True,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    nw = config.runtime.num_workers
    for epoch in range(stage_cfg.epochs):
        train_ds.set_epoch(epoch)
        train_loader: DataLoader[Any] = DataLoader(
            _TorchIterableWrapper(train_ds),
            batch_size=micro_bs,
            num_workers=nw,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(nw > 0),
            prefetch_factor=(4 if nw > 0 else None),
            collate_fn=collator,
        )
        for batch in train_loader:
            if _train_step_batch(model, batch, config=config, ctx=ctx):
                _maybe_log_eval_and_save(model, tokenizer, config=config, ctx=ctx)

    if ctx.val_loader is not None:
        final_metrics = evaluate_model(
            model, ctx.val_loader, device, amp_dtype=amp_dtype
        )
        print(
            f"[{stage_name}] FINAL EVAL F0.5={final_metrics.f05:.4f} "
            f"P={final_metrics.precision:.4f} R={final_metrics.recall:.4f} "
            f"clean_fp={final_metrics.clean_sentence_fp_rate:.4f}",
            flush=True,
        )
        if final_metrics.f05 >= ctx.best_metrics.f05:
            ctx.best_metrics = final_metrics
            model.save_checkpoint(ctx.best_dir, tokenizer)
    elif not ctx.best_dir.exists():
        model.save_checkpoint(ctx.best_dir, tokenizer)

    return StageRunSummary(
        stage_name=stage_name,
        optimizer_steps=ctx.opt_step,
        best_val_f05=max(0.0, ctx.best_metrics.f05),
        best_val_precision=ctx.best_metrics.precision,
        best_val_recall=ctx.best_metrics.recall,
        best_clean_fp_rate=ctx.best_metrics.clean_sentence_fp_rate,
        elapsed_sec=round(time.monotonic() - ctx.t_start, 1),
        best_checkpoint_dir=str(ctx.best_dir),
    )


def run_curriculum(
    config: TrainConfig,
    *,
    resume_from: Path | None = None,
    only_stages: set[str] | None = None,
) -> list[StageRunSummary]:
    """Run the complete 3-stage Ettin-68M GECToR fine-tuning curriculum.

    Args:
        config: Validated ``TrainConfig``.
        resume_from: Optional checkpoint directory to initialize weights from.
        only_stages: Optional subset of stage names to run (e.g. ``{"stage3_polish"}``).

    Returns:
        Ordered list of ``StageRunSummary`` records.
    """
    torch.manual_seed(config.runtime.seed)
    device, _, _ = _select_device_and_dtype()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True

    tokenizer, padded_vocab = prepare_ettin_tokenizer(
        config.model.backbone_model,
        protected_token=config.model.protected_token,
        pad_multiple=config.model.embedding_pad_multiple,
    )
    if resume_from is not None:
        model = EttinGECToR.load_checkpoint(resume_from, map_location="cpu")
    else:
        model = EttinGECToR(config.model, padded_vocab_size=padded_vocab)
    model.to(device)

    schedule = [
        ("stage0_cold_start", config.stage0_cold_start),
        ("stage1_synthetic", config.stage1_synthetic),
        ("stage2_clean_room", config.stage2_clean_room),
        ("stage3_polish", config.stage3_polish),
    ]

    summaries: list[StageRunSummary] = []
    for name, stage_cfg in schedule:
        if not stage_cfg.enabled:
            continue
        if only_stages is not None and name not in only_stages:
            continue
        summary = _run_single_stage(
            model,
            tokenizer,
            config,
            stage_name=name,
            stage_cfg=stage_cfg,
        )
        summaries.append(summary)

        best_path = Path(summary.best_checkpoint_dir)
        if best_path.is_dir():
            state = torch.load(
                best_path / "model.pt", map_location=device, weights_only=True
            )
            model.load_state_dict(state)

    final_dir = config.paths.output_dir / "final_best"
    model.save_checkpoint(final_dir, tokenizer)

    report_path = config.paths.output_dir / "training_summary.json"
    report_path.write_text(
        json.dumps([asdict(s) for s in summaries], indent=2) + "\n",
        encoding="utf-8",
    )
    return summaries
