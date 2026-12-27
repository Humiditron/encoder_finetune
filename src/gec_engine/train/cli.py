"""CLI entrypoint for Phase B Ettin-68M 3-stage GECToR fine-tuning."""

__all__ = ["main"]

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from gec_engine.train.config import TrainPathsConfig, load_train_config
from gec_engine.train.trainer import run_curriculum


def _build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``gec-train``."""
    parser = argparse.ArgumentParser(
        prog="gec-train",
        description="Run 3-stage Ettin-68M GECToR fine-tuning (SPEC-WG-GEC-001 Rev 0.2.0).",
    )
    parser.add_argument("--config", default="configs/train_ettin_68m.toml")
    parser.add_argument("--shards-dir", default=None, help="Override shards directory.")
    parser.add_argument("--vocab-dir", default=None, help="Override vocab directory.")
    parser.add_argument("--output-dir", default=None, help="Override checkpoints output dir.")
    parser.add_argument("--resume-from", default=None, help="Resume weights from checkpoint dir.")
    parser.add_argument(
        "--stages",
        default=None,
        help="Comma-separated subset of stages (e.g. stage0_cold_start,stage1_synthetic).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``gec-train``."""
    args = _build_parser().parse_args(argv)
    cfg = load_train_config(Path(args.config))

    if args.shards_dir or args.vocab_dir or args.output_dir:
        updated_paths = TrainPathsConfig(
            shards_dir=Path(args.shards_dir) if args.shards_dir else cfg.paths.shards_dir,
            vocab_dir=Path(args.vocab_dir) if args.vocab_dir else cfg.paths.vocab_dir,
            output_dir=Path(args.output_dir) if args.output_dir else cfg.paths.output_dir,
        )
        cfg = cfg.model_copy(update={"paths": updated_paths})

    only_stages = (
        {s.strip() for s in args.stages.split(",") if s.strip()}
        if args.stages
        else None
    )
    resume = Path(args.resume_from) if args.resume_from else None

    summaries = run_curriculum(cfg, resume_from=resume, only_stages=only_stages)
    print(json.dumps([asdict(s) for s in summaries], indent=2))
