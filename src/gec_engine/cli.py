"""Command-line interface for Track A GEC data preparation."""

__all__ = ["main"]

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import duckdb

from gec_engine.config import load_config
from gec_engine.data.assemble_v1 import assemble_v1_dataset
from gec_engine.data.download import (
    download_c4_200m,
    download_fineweb_edu_shards,
    iter_c4_200m_pairs,
    iter_fineweb_sentences,
)
from gec_engine.data.eval_builder import (
    build_eval_csv,
    download_disjoint_fineweb_shard,
    load_disjoint_sentences,
)
from gec_engine.data.eval_slot import ingest_eval_dataset
from gec_engine.data.gemini_batch import (
    DEFAULT_GEMINI_BATCH_MODEL,
    BatchPrepareOptions,
    BatchQueueOptions,
    archive_batch_outputs,
    ingest_batch_output_jsonl,
    prepare_batch_requests,
    restage_distilled_ascii,
    run_batch_queue,
    submit_gemini_batch,
    watch_gemini_batch,
)
from gec_engine.data.pipeline import normalize_staged_shards, run_full_pipeline
from gec_engine.data.polish_v2 import run_build_polish_v2
from gec_engine.data.tagger import verify_ettin_tokenizer


def _cmd_verify_tokenizer(args: argparse.Namespace) -> None:
    """Verify Ettin-68M tokenizer, <PROTECTED> atomicity, and subword alignment."""
    cfg = load_config(Path(args.config))
    report = verify_ettin_tokenizer(
        cfg.project.backbone_model,
        protected_token=cfg.project.protected_token,
        pad_multiple=cfg.project.embedding_pad_multiple,
        max_seq_len=cfg.project.max_seq_len,
    )
    print(
        json.dumps(
            {
                "model_name": report.model_name,
                "base_vocab_size": report.base_vocab_size,
                "vocab_with_protected": report.vocab_with_protected,
                "padded_embedding_size": report.padded_embedding_size,
                "protected_token_id": report.protected_token_id,
                "protected_is_single_token": report.protected_is_single_token,
                "typo_unk_count": report.typo_unk_count,
                "subword_alignment_ok": report.subword_alignment_ok,
            },
            indent=2,
        )
    )


def _cmd_download(args: argparse.Namespace) -> None:
    """Download Track A source corpora into raw_dir."""
    cfg = load_config(Path(args.config))
    if args.source in {"all", "c4"}:
        path = download_c4_200m(
            cfg.paths.raw_dir, repo_id=cfg.stage1_c4_200m.hf_repo
        )
        print(f"Downloaded C4_200M archive: {path}")
    if args.source in {"all", "fineweb"}:
        paths = download_fineweb_edu_shards(
            cfg.paths.raw_dir,
            repo_id=cfg.stage2_clean_room.hf_repo,
            subset=cfg.stage2_clean_room.hf_subset,
            num_shards=args.fineweb_shards,
        )
        for p in paths:
            print(f"Downloaded FineWeb-EDU shard: {p}")


def _cmd_prepare(args: argparse.Namespace) -> None:
    """Run filtering, alignment, 5k vocab build, and Parquet shard encoding."""
    cfg = load_config(Path(args.config))
    manifest = run_full_pipeline(
        cfg, stage=args.stage, limit_rows=args.limit_rows
    )
    print(json.dumps(manifest, indent=2))


def _cmd_batch_prepare(args: argparse.Namespace) -> None:
    """Build Gemini Batch API JSONL request files locally (zero API spend)."""
    cfg = load_config(Path(args.config))
    if args.stream == "stream1a_distill":
        c4_zip = cfg.paths.raw_dir / "c4_200m" / "data.zip"
        sentences = (src for src, _tgt in iter_c4_200m_pairs(c4_zip))
    else:
        fineweb_files = sorted((cfg.paths.raw_dir / "fineweb_edu").rglob("*.parquet"))
        sentences = iter_fineweb_sentences(fineweb_files)

    summary = prepare_batch_requests(
        sentences,
        Path(args.output_dir),
        options=BatchPrepareOptions(
            stream=args.stream,
            target_sentences=args.count,
            items_per_request=args.items_per_request,
            seed=cfg.project.seed + 100,
        ),
    )
    print(json.dumps(asdict(summary), indent=2))


def _cmd_batch_submit(args: argparse.Namespace) -> None:
    """Upload JSONL and submit an asynchronous Gemini Batch API job."""
    result = submit_gemini_batch(
        Path(args.requests_jsonl),
        key_file=Path(args.key_file),
        model=args.model,
        display_name=args.display_name,
    )
    print(json.dumps(result, indent=2))


def _cmd_restage_distilled(args: argparse.Namespace) -> None:
    """Re-clean and re-filter raw Gemini outputs into pure-ASCII staged Parquet."""
    cfg = load_config(Path(args.config))
    summary = restage_distilled_ascii(
        Path(args.batch_dir),
        Path(args.output_dir),
        cfg,
        max_word_edits=args.max_word_edits,
    )
    print(json.dumps(summary, indent=2))


def _cmd_archive_distilled(args: argparse.Namespace) -> None:
    """Archive all paid Gemini outputs (accepted + rejected) to Parquet and CSV."""
    cfg = load_config(Path(args.config))
    summary = archive_batch_outputs(
        Path(args.batch_dir),
        Path(args.output_parquet),
        cfg,
        output_csv=Path(args.output_csv) if args.output_csv else None,
    )
    print(json.dumps(summary, indent=2))


def _cmd_assemble_v1(args: argparse.Namespace) -> None:
    """Assemble clean v1.0.0 Stage I-III Parquet shards and 5k vocab v2."""
    cfg = load_config(Path(args.config))
    summary = assemble_v1_dataset(
        cfg,
        supplement_errorful=args.supplement_errorful,
        stage3_total=args.stage3_total,
    )
    print(json.dumps(asdict(summary), indent=2))


def _cmd_batch_run_all(args: argparse.Namespace) -> None:
    """Resumably submit, poll, download, and ingest all chunks in data/batch/chunks."""
    cfg = load_config(Path(args.config))
    summary = run_batch_queue(
        Path(args.batch_dir),
        cfg,
        options=BatchQueueOptions(
            key_file=Path(args.key_file),
            model=args.model,
            max_concurrent=args.max_concurrent,
            poll_seconds=args.poll_sec,
        ),
    )
    print(json.dumps(summary, indent=2))


def _cmd_batch_watch(args: argparse.Namespace) -> None:
    """Poll a Gemini Batch job until completion and download output JSONL."""
    result = watch_gemini_batch(
        args.job,
        key_file=Path(args.key_file),
        output_jsonl=Path(args.output_jsonl),
        poll_seconds=args.poll_sec,
    )
    print(json.dumps(result, indent=2))


def _cmd_batch_ingest(args: argparse.Namespace) -> None:
    """Parse Gemini Batch output JSONL with hygiene + Round-Trip Decode Gate."""
    cfg = load_config(Path(args.config))
    summary = ingest_batch_output_jsonl(
        Path(args.output_jsonl),
        Path(args.index_jsonl),
        output_parquet=Path(args.output_parquet),
        config=cfg,
        stream=args.stream,
    )
    print(json.dumps(asdict(summary), indent=2))


def _cmd_build_polish_v2(args: argparse.Namespace) -> None:
    """Build targeted Stage III Polish v2 shards reusing frozen 5k tag vocab."""
    from dataclasses import asdict

    cfg = load_config(Path(args.config))
    summary = run_build_polish_v2(
        cfg,
        target_train=args.train_rows,
        target_val=args.val_rows,
    )
    print(json.dumps(asdict(summary), indent=2))


def _cmd_normalize_staged(args: argparse.Namespace) -> None:
    """Normalize Unicode punctuation in existing staged shards and re-encode."""
    cfg = load_config(Path(args.config))
    summary = normalize_staged_shards(cfg)
    print(json.dumps(summary, indent=2))


def _cmd_build_eval(args: argparse.Namespace) -> None:
    """Generate a disjoint 6,000-row SPEC-WG-EVAL-001 CSV and optionally ingest it."""
    cfg = load_config(Path(args.config))
    parquet_path = Path(args.input_parquet) if args.input_parquet else None
    text_path = Path(args.input_text) if args.input_text else None

    if parquet_path is None and text_path is None:
        parquet_path = download_disjoint_fineweb_shard(
            cfg.paths.raw_dir,
            repo_id=cfg.stage2_clean_room.hf_repo,
            subset=cfg.stage2_clean_room.hf_subset,
            shard_index=args.shard_index,
        )

    output_csv = Path(args.output) if args.output else (
        cfg.paths.eval_dir / "spec_wg_eval_001_raw.csv"
    )
    sentences = load_disjoint_sentences(
        parquet_path=parquet_path, text_path=text_path
    )
    summary = build_eval_csv(
        sentences,
        output_csv,
        cfg.eval_slot,
        seed=cfg.project.seed + 1001,
        protected_token=cfg.project.protected_token,
    )
    report: dict[str, object] = {
        "output_csv": str(summary.output_path),
        "total_rows": summary.total_rows,
        "auto_correct_rows": summary.auto_correct_rows,
        "suggest_rows": summary.suggest_rows,
        "ignore_rows": summary.ignore_rows,
    }
    if args.ingest:
        split = ingest_eval_dataset(
            summary.output_path,
            cfg.paths.eval_dir,
            cfg.eval_slot,
            seed=cfg.project.seed,
        )
        report["cal_val_path"] = str(split.cal_val_path)
        report["locked_test_path"] = str(split.locked_test_path)
        report["locked_test_sha256"] = split.locked_test_sha256
    print(json.dumps(report, indent=2))


def _cmd_ingest_eval(args: argparse.Namespace) -> None:
    """Validate and split SPEC-WG-EVAL-001 into cal_val and locked_test."""
    cfg = load_config(Path(args.config))
    summary = ingest_eval_dataset(
        Path(args.input),
        cfg.paths.eval_dir,
        cfg.eval_slot,
        seed=cfg.project.seed,
    )
    print(
        json.dumps(
            {
                "total_rows": summary.total_rows,
                "cal_val_rows": summary.cal_val_rows,
                "locked_test_rows": summary.locked_test_rows,
                "cal_val_path": str(summary.cal_val_path),
                "locked_test_path": str(summary.locked_test_path),
                "locked_test_sha256": summary.locked_test_sha256,
            },
            indent=2,
        )
    )


def _cmd_stats(args: argparse.Namespace) -> None:
    """Query encoded Parquet shards with DuckDB and print stage distributions."""
    cfg = load_config(Path(args.config))
    glob_pattern = str((cfg.paths.shards_dir / "**" / "*.parquet").as_posix())
    query = (
        "SELECT stage, split, COUNT(*) AS rows, "
        "ROUND(100.0 * AVG(CAST(is_identity AS DOUBLE)), 2) AS identity_pct, "
        "ROUND(100.0 * AVG(CAST(has_protected AS DOUBLE)), 2) AS protected_pct, "
        "ROUND(AVG(len(source_tokens)), 2) AS avg_words "
        f"FROM read_parquet('{glob_pattern}') "
        "GROUP BY stage, split ORDER BY stage, split"
    )
    rel = duckdb.sql(query)
    rel.show()


def _add_batch_subparsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register Gemini Batch API distillation subcommands."""
    p_bp = sub.add_parser(
        "batch-prepare",
        help="Build Gemini Batch API JSONL request files locally (zero API spend).",
    )
    p_bp.add_argument("--config", default="configs/track_a_full.toml")
    p_bp.add_argument(
        "--stream",
        choices=("stream1a_distill", "stream1b_synth"),
        required=True,
    )
    p_bp.add_argument("--count", type=int, default=200_000)
    p_bp.add_argument("--items-per-request", type=int, default=20)
    p_bp.add_argument("--output-dir", default="data/batch")
    p_bp.set_defaults(func=_cmd_batch_prepare)

    p_bs = sub.add_parser(
        "batch-submit",
        help="Submit a prepared JSONL file to Google Gemini Batch API.",
    )
    p_bs.add_argument("--requests-jsonl", required=True)
    p_bs.add_argument(
        "--key-file",
        required=True,
        help="Path to local file containing the Gemini API key (does not read env vars).",
    )
    p_bs.add_argument("--model", default=DEFAULT_GEMINI_BATCH_MODEL)
    p_bs.add_argument("--display-name", default="gec-v1-distill")
    p_bs.set_defaults(func=_cmd_batch_submit)

    p_rs = sub.add_parser(
        "restage-distilled",
        help="Re-clean and re-filter all raw Gemini outputs into pure-ASCII staged Parquet.",
    )
    p_rs.add_argument("--config", default="configs/track_a_full.toml")
    p_rs.add_argument("--batch-dir", default="data/batch")
    p_rs.add_argument("--output-dir", default="data/staged_ascii/distilled")
    p_rs.add_argument("--max-word-edits", type=int, default=5)
    p_rs.set_defaults(func=_cmd_restage_distilled)

    p_arch = sub.add_parser(
        "archive-distilled",
        help="Archive all paid Gemini Batch outputs (accepted + rejected) to zstd Parquet.",
    )
    p_arch.add_argument("--config", default="configs/track_a_full.toml")
    p_arch.add_argument("--batch-dir", default="data/batch")
    p_arch.add_argument(
        "--output-parquet", default="data/archive/gemini_distilled_archive.parquet"
    )
    p_arch.add_argument(
        "--output-csv", default="data/archive/gemini_distilled_archive.csv"
    )
    p_arch.set_defaults(func=_cmd_archive_distilled)

    p_av1 = sub.add_parser(
        "assemble-v1",
        help="Assemble v1.0.0 Stage I-III shards + clean vocab v2 from Stage I + Gemini distilled.",
    )
    p_av1.add_argument("--config", default="configs/track_a_full.toml")
    p_av1.add_argument("--supplement-errorful", type=int, default=150_000)
    p_av1.add_argument("--stage3-total", type=int, default=120_000)
    p_av1.set_defaults(func=_cmd_assemble_v1)

    p_bra = sub.add_parser(
        "batch-run-all",
        help="Resumably submit, poll, download, and ingest all batch chunks automatically.",
    )
    p_bra.add_argument("--config", default="configs/track_a_full.toml")
    p_bra.add_argument("--batch-dir", default="data/batch")
    p_bra.add_argument("--key-file", required=True)
    p_bra.add_argument("--model", default=DEFAULT_GEMINI_BATCH_MODEL)
    p_bra.add_argument("--max-concurrent", type=int, default=2)
    p_bra.add_argument("--poll-sec", type=int, default=60)
    p_bra.set_defaults(func=_cmd_batch_run_all)

    p_bw = sub.add_parser(
        "batch-watch",
        help="Poll a Gemini Batch job until done and download its output JSONL.",
    )
    p_bw.add_argument("--job", required=True)
    p_bw.add_argument("--key-file", required=True)
    p_bw.add_argument("--output-jsonl", required=True)
    p_bw.add_argument("--poll-sec", type=int, default=60)
    p_bw.set_defaults(func=_cmd_batch_watch)

    p_bi = sub.add_parser(
        "batch-ingest",
        help="Ingest downloaded Gemini Batch output JSONL into verified Parquet.",
    )
    p_bi.add_argument("--config", default="configs/track_a_full.toml")
    p_bi.add_argument(
        "--stream",
        choices=("stream1a_distill", "stream1b_synth"),
        required=True,
    )
    p_bi.add_argument("--output-jsonl", required=True)
    p_bi.add_argument("--index-jsonl", required=True)
    p_bi.add_argument("--output-parquet", required=True)
    p_bi.set_defaults(func=_cmd_batch_ingest)


def _build_parser() -> argparse.ArgumentParser:
    """Construct the ``gec-data`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="gec-data",
        description="Track A commercial clean-room GEC data preparation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tok = sub.add_parser("verify-tokenizer", help="Verify Ettin-68M tokenizer.")
    p_tok.add_argument("--config", default="configs/track_a_full.toml")
    p_tok.set_defaults(func=_cmd_verify_tokenizer)

    p_dl = sub.add_parser("download", help="Download Track A source corpora.")
    p_dl.add_argument("--config", default="configs/track_a_full.toml")
    p_dl.add_argument("--source", choices=("all", "c4", "fineweb"), default="all")
    p_dl.add_argument("--fineweb-shards", type=int, default=1)
    p_dl.set_defaults(func=_cmd_download)

    p_prep = sub.add_parser("prepare", help="Prepare Stage I-III Parquet shards.")
    p_prep.add_argument("--config", default="configs/track_a_full.toml")
    p_prep.add_argument(
        "--stage", choices=("all", "stage1", "stage2", "stage3"), default="all"
    )
    p_prep.add_argument("--limit-rows", type=int, default=None)
    p_prep.set_defaults(func=_cmd_prepare)

    _add_batch_subparsers(sub)

    p_p2 = sub.add_parser(
        "build-polish-v2",
        help="Build targeted Stage III Polish v2 confusable/contraction shards.",
    )
    p_p2.add_argument("--config", default="configs/track_a_full.toml")
    p_p2.add_argument("--train-rows", type=int, default=100_000)
    p_p2.add_argument("--val-rows", type=int, default=2_500)
    p_p2.set_defaults(func=_cmd_build_polish_v2)

    p_norm = sub.add_parser(
        "normalize-staged",
        help="Normalize Unicode punctuation in existing staged shards and re-encode.",
    )
    p_norm.add_argument("--config", default="configs/track_a_full.toml")
    p_norm.set_defaults(func=_cmd_normalize_staged)

    p_beval = sub.add_parser(
        "build-eval",
        help="Build a disjoint 6,000-row SPEC-WG-EVAL-001 CSV from FineWeb shard 1 or local prose.",
    )
    p_beval.add_argument("--config", default="configs/track_a_full.toml")
    p_beval.add_argument("--input-parquet", default=None)
    p_beval.add_argument("--input-text", default=None)
    p_beval.add_argument("--shard-index", type=int, default=1)
    p_beval.add_argument("--output", default=None)
    p_beval.add_argument("--ingest", action="store_true")
    p_beval.set_defaults(func=_cmd_build_eval)

    p_eval = sub.add_parser("ingest-eval", help="Validate & split SPEC-WG-EVAL-001.")
    p_eval.add_argument("--config", default="configs/track_a_full.toml")
    p_eval.add_argument("--input", required=True)
    p_eval.set_defaults(func=_cmd_ingest_eval)

    p_stats = sub.add_parser("stats", help="Print DuckDB shard distribution stats.")
    p_stats.add_argument("--config", default="configs/track_a_full.toml")
    p_stats.set_defaults(func=_cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for the ``gec-data`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.func(args)
