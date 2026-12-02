"""Command-line interface for egoproof artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from egoproof.io import read_jsonl
from egoproof.gates import run_admission_gates, run_preflight
from egoproof.migration import migrate_artifact
from egoproof.models import CLAIM_LAYERS, EventRecord, QuestionRecord
from egoproof.readable import build_event_index, render_candidates, render_events
from egoproof.validation import validate_artifact_dir
from egoproof.workflow import build_dataset, convert_dataset, generate_from_events


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evidence-linked process-claim benchmark tools")
    commands = parser.add_subparsers(dest="command", required=True)

    convert = commands.add_parser("convert", help="Convert official labels to unified events")
    convert.add_argument("--dataset", required=True)
    convert.add_argument("--source", required=True)
    convert.add_argument(
        "--split", default="all",
        help="Dataset split name (default: all; filters only when a matching split file exists)",
    )
    convert.add_argument("--out", required=True, help="Output artifact directory")
    convert.add_argument("--download-date", help="Dataset download date for the manifest")
    convert.add_argument(
        "--media-checksums", choices=("none", "stat", "sha256"), default="none",
        help="Media checksum policy recorded in the manifest",
    )

    generate = commands.add_parser(
        "generate", help="Generate unique candidate questions from events"
    )
    generate.add_argument("--events", required=True)
    generate.add_argument(
        "--out", required=True, help="Output candidate questions JSONL"
    )
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument(
        "--include-blocked", action="store_true",
        help="Also generate questions for blocked templates",
    )

    validate = commands.add_parser("validate", help="Validate a complete artifact directory")
    validate.add_argument("--artifact-dir", required=True)

    preflight = commands.add_parser(
        "preflight", help="Run deterministic artifact-integrity checks"
    )
    preflight.add_argument("--artifact-dir", required=True)

    gate = commands.add_parser("gate", help="Run admission gates on candidate questions")
    gate.add_argument("--artifact-dir", required=True)
    gate.add_argument(
        "--gates",
        required=True,
        help="Comma-separated admission gates to run; A,C,D,E are supported",
    )

    migrate = commands.add_parser(
        "migrate", help="Explicitly migrate a legacy artifact into a new directory"
    )
    migrate.add_argument("--artifact-dir", required=True)
    migrate.add_argument("--out", required=True)
    migrate.add_argument("--benchmark-version", required=True)

    inspect = commands.add_parser("inspect", help="Show human-readable artifact records")
    inspect.add_argument("--artifact-dir", required=True)
    inspect.add_argument("--kind", choices=("events", "questions"), required=True)
    inspect.add_argument("--video-id")
    inspect.add_argument("--record-id", help="Exact event_id or question_id")
    inspect.add_argument("--family")
    inspect.add_argument("--chain-layer", choices=sorted(CLAIM_LAYERS))
    inspect.add_argument("--limit", type=int, default=20)
    inspect.add_argument(
        "--format", choices=("json", "text", "markdown"), default="json",
        help="Output format (default: complete canonical records as a JSON array)",
    )
    inspect.add_argument("--verbose", action="store_true")
    inspect.add_argument("--out", help="Optional JSON, text, or Markdown output file")

    scan_microqr = commands.add_parser(
        "scan-microqr",
        help="Decode EgoOops source-video MicroQR markers into tracks and text",
    )
    scan_microqr.add_argument(
        "--source", required=True, help="EgoOops dataset source directory"
    )
    scan_microqr.add_argument(
        "--out",
        help=(
            "Output directory; defaults to "
            "<source>/derived/microqr_sightings_v2"
        ),
    )
    scan_microqr.add_argument(
        "--task", help="Optional EgoOops task filter, such as electronics"
    )
    scan_microqr.add_argument(
        "--video-id", help="Optional source video ID filter, such as S1790009"
    )
    scan_microqr.add_argument(
        "--fps", type=float, default=2.0, help="Source-video sampling FPS, default 2"
    )
    scan_microqr.add_argument(
        "--workers", type=int, default=1, help="Concurrent videos to scan, default 1"
    )
    scan_microqr.add_argument(
        "--ffmpeg", default="ffmpeg", help="ffmpeg executable path"
    )
    scan_microqr.add_argument(
        "--overwrite", action="store_true", help="Replace existing complete outputs"
    )
    scan_microqr.add_argument(
        "--dry-run", action="store_true", help="List selected videos without scanning"
    )

    overlay = commands.add_parser("render-microqr-overlay", help="Overlay confirmed MicroQR badges on source videos")
    overlay.add_argument("--source", required=True)
    overlay.add_argument("--sightings-dir")
    overlay.add_argument("--out")
    overlay.add_argument("--task")
    overlay.add_argument("--exclude-video-id", action="append", default=[])
    overlay.add_argument("--report", help="Separate report path for a disjoint batch")
    overlay.add_argument("--video-id")
    overlay.add_argument("--workers", type=int, default=1)
    overlay.add_argument("--threads", type=int, default=2)
    overlay.add_argument("--ffmpeg", default="ffmpeg")
    overlay.add_argument("--ffprobe", default="ffprobe")
    overlay.add_argument("--font", default="/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf")
    overlay.add_argument("--dry-run", action="store_true")
    overlay.add_argument("--overwrite", action="store_true")
    overlay.add_argument("--sample-per-task", action="store_true", help="Render only the first video of each selected task")

    build = commands.add_parser("build", help="Run convert, generate, and validate")
    build.add_argument("--dataset", required=True)
    build.add_argument("--source", required=True)
    build.add_argument(
        "--split", default="all",
        help="Dataset split name (default: all; filters only when a matching split file exists)",
    )
    build.add_argument("--out", required=True, help="Output artifact directory")
    build.add_argument("--seed", type=int, default=42)
    build.add_argument(
        "--include-blocked", action="store_true",
        help="Also generate questions for blocked templates",
    )
    build.add_argument("--download-date", help="Dataset download date for the manifest")
    build.add_argument(
        "--media-checksums", choices=("none", "stat", "sha256"), default="none",
        help="Media checksum policy recorded in the manifest",
    )

    benchmark = commands.add_parser(
        "benchmark", help="Prepare and run candidate-qualification pilots"
    )
    benchmark_commands = benchmark.add_subparsers(
        dest="benchmark_command", required=True
    )
    prepare = benchmark_commands.add_parser("prepare", help="Select a deterministic pilot")
    prepare.add_argument("--artifact-dir", required=True)
    prepare.add_argument("--dataset-dir", required=True)
    prepare.add_argument("--out", required=True)
    prepare.add_argument(
        "--segments", type=int,
        help="Single-segment sampling-unit limit; default 50",
    )
    prepare.add_argument(
        "--segment-pairs", type=int,
        help="Segment-pair sampling-unit limit; default 50",
    )
    prepare.add_argument(
        "--step-windows", type=int,
        help="Three-segment order-window sampling-unit limit; default 50",
    )
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument(
        "--all-main-score", action="store_true",
        help="Select every eligible main-score sampling unit",
    )
    prepare.add_argument(
        "--reuse-run",
        help="Seed immutable media and current complete results from another run",
    )

    materialize = benchmark_commands.add_parser(
        "materialize", help="Render exact-input video assets"
    )
    materialize.add_argument("--run-dir", required=True)
    materialize.add_argument("--fps", type=float, default=2.0)
    materialize.add_argument("--short-side", type=int, default=448)
    materialize.add_argument("--crf", type=int, default=20)
    materialize.add_argument("--separator-sec", type=float, default=0.5)
    materialize.add_argument("--workers", type=int, default=1)
    materialize.add_argument("--ffmpeg", default="ffmpeg")
    materialize.add_argument("--ffprobe", default="ffprobe")
    materialize.add_argument(
        "--media-pool",
        default=None,
        help=(
            "Directory of previously encoded <media_hash>.mp4/.json assets to "
            "reuse instead of re-encoding when the source video, clip spans, "
            "and encode policy match exactly"
        ),
    )

    render_prompts_cmd = benchmark_commands.add_parser(
        "render-prompts", help="Render prompt text for each configured prompt condition"
    )
    render_prompts_cmd.add_argument("--run-dir", required=True)
    render_prompts_cmd.add_argument("--prompt-modes", default="none")

    run = benchmark_commands.add_parser("run", help="Run one request per pilot question")
    run.add_argument("--run-dir", required=True)
    run.add_argument("--provider", default="local-qwen")
    run.add_argument("--model", default="qwen2.5-vl-7b")
    run.add_argument("--base-url", default="http://localhost:8001/v1")
    run.add_argument("--api-key", default="not-needed")
    run.add_argument("--conditions", default="video,text")
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--retries", type=int, default=2)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--per-template", type=int)
    run.add_argument("--collect-option-probabilities", action="store_true")
    run.add_argument("--probability-output-dir")
    run.add_argument(
        "--video-sampling-fps",
        type=float,
        help="Optional video sampling FPS override; omitted by default",
    )
    run.add_argument(
        "--video-max-frames",
        type=int,
        default=32,
        help="Maximum video frames per request, default 32",
    )

    from egoproof.benchmark import strategies

    release = benchmark_commands.add_parser(
        "run-release", help="Run the Questions release bank (no Gold is read)")
    release.add_argument("--run-dir", required=True)
    release.add_argument("--package", default="files/Questions")
    release.add_argument("--model", required=True)
    release.add_argument("--media-root", required=True,
                         help="Directory against which media canonical_path values resolve")
    release.add_argument("--media-variant", required=True,
                         help="Label of the visual input, e.g. original or badge")
    release.add_argument("--base-url", default="http://localhost:8001/v1")
    release.add_argument("--api-key", default="not-needed")
    release.add_argument("--conditions", default="clean,neutral,helpful,misleading")
    release.add_argument("--experiments", default="",
                         help="Comma-separated registered paper diagnostics, e.g. "
                              "visual_control; default none")
    release.add_argument("--no-main", action="store_true",
                         help="Run only the selected experiments")
    release.add_argument("--dataset", action="append", dest="datasets", default=[])
    release.add_argument("--question-id", action="append", dest="question_ids", default=[])
    release.add_argument("--video-fps", type=float, default=30.0,
                         help="Sampling FPS sent with each video (default 30, the frame-cap setting)")
    release.add_argument("--video-max-frames", type=int, default=32)
    release.add_argument("--workers", type=int, default=4)
    release.add_argument("--retries", type=int, default=2)
    release.add_argument("--skip-option-probabilities", action="store_true",
                         help="Do not score option_prefix_v1; recorded as skipped")
    release.add_argument("--technical-smoke", action="store_true",
                         help="Allow selected Clean joined questions from an unreviewed candidate; no formal score")
    release.add_argument("--mitigation", default="none",
                         choices=["none", *strategies.names(), "verdict"],
                         help="Inference-time mitigation")
    release.add_argument("--reasoning-max-tokens", type=int, default=0,
                         help="Native-thinking budget (reasoning + answer); 0 keeps the "
                              "64-token JSON-only protocol. Needs vLLM --reasoning-parser")

    probabilities = benchmark_commands.add_parser(
        "score-probabilities", help="Re-score saved option answers without regenerating them")
    probabilities.add_argument("--run-dir", required=True)
    probabilities.add_argument("--model", required=True)
    probabilities.add_argument("--base-url", default="http://localhost:8001/v1")
    probabilities.add_argument("--api-key", default="not-needed")
    probabilities.add_argument("--workers", type=int, default=4)
    probabilities.add_argument("--retries", type=int, default=2)
    probabilities.add_argument("--resume", action="store_true")
    probabilities.add_argument("--output-dir")
    probabilities.add_argument("--question-id", action="append", dest="question_ids",
                               help="Limit to these questions, keeping all saved conditions")

    release_score = benchmark_commands.add_parser(
        "score-release", help="Score a completed run-release directory against release Gold")
    release_score.add_argument("--run-dir", required=True)
    release_score.add_argument("--model", required=True)
    release_score.add_argument("--package", default="files/Questions")
    release_score.add_argument("--bootstrap-iterations", type=int, default=2000,
                               help="Physical-recording bootstrap replicates; 0 skips the stage")
    release_score.add_argument("--bootstrap-seed", type=int, default=20261021)
    release_score.add_argument("--dca-registry", default=None,
                               help="registered DCA registry (default: the repository's paper-table registry)")

    compare = benchmark_commands.add_parser(
        "compare-release", help="Paired bootstrap difference of two scored release runs")
    compare.add_argument("--package", default="files/Questions")
    compare.add_argument("--left-run-dir", required=True)
    compare.add_argument("--left-model", required=True)
    compare.add_argument("--right-run-dir", required=True)
    compare.add_argument("--right-model", required=True)
    compare.add_argument("--output-dir", required=True)
    compare.add_argument("--bootstrap-iterations", type=int, default=2000)
    compare.add_argument("--bootstrap-seed", type=int, default=20261021)

    score = benchmark_commands.add_parser("score", help="Score a completed pilot run")
    score.add_argument("--run-dir", required=True)
    score.add_argument("--model", help="Score only this model within the shared run")
    score.add_argument("--bootstrap-iterations", type=int, default=2000)
    score.add_argument("--bootstrap-seed", type=int, default=42)
    from egoproof.diagnostics.cli import register as register_diagnostics
    register_diagnostics(commands)
    return parser


def _benchmark(args: argparse.Namespace) -> dict:
    if args.benchmark_command == "prepare":
        from egoproof.benchmark.selection import prepare_pilot
        return prepare_pilot(
            args.artifact_dir, args.dataset_dir, args.out,
            segments=args.segments, segment_pairs=args.segment_pairs,
            step_windows=args.step_windows,
            seed=args.seed, all_main_score=args.all_main_score,
            reuse_run=args.reuse_run,
        )
    if args.benchmark_command == "materialize":
        from egoproof.benchmark.media import materialize_media
        return materialize_media(
            args.run_dir, fps=args.fps, short_side=args.short_side,
            crf=args.crf, separator_sec=args.separator_sec,
            workers=args.workers,
            ffmpeg_bin=args.ffmpeg, ffprobe_bin=args.ffprobe,
            media_pool_dir=args.media_pool,
        )
    if args.benchmark_command == "render-prompts":
        from egoproof.benchmark.prompt_generation import render_prompts
        prompt_modes = tuple(
            value.strip() for value in args.prompt_modes.split(",") if value.strip()
        )
        return render_prompts(args.run_dir, prompt_modes=prompt_modes)
    if args.benchmark_command == "run":
        from egoproof.benchmark.runner import run_benchmark
        conditions = tuple(
            value.strip() for value in args.conditions.split(",") if value.strip()
        )
        return run_benchmark(
            args.run_dir, provider=args.provider, model=args.model,
            base_url=args.base_url, api_key=args.api_key,
            conditions=conditions, workers=args.workers, retries=args.retries,
            resume=args.resume, per_template=args.per_template,
            video_sampling_fps=args.video_sampling_fps,
            video_max_frames=args.video_max_frames,
            collect_option_probabilities=args.collect_option_probabilities,
            probability_output_dir=args.probability_output_dir,
        )
    if args.benchmark_command == "run-release":
        from egoproof.benchmark.questions_release import run_release

        def split(value: str) -> tuple[str, ...]:
            return tuple(item.strip() for item in value.split(",") if item.strip())

        return run_release(
            args.run_dir, package=args.package, model=args.model,
            media_root=args.media_root, media_variant=args.media_variant,
            base_url=args.base_url, api_key=args.api_key,
            conditions=split(args.conditions), experiments=split(args.experiments),
            include_main=not args.no_main, datasets=tuple(args.datasets),
            question_ids=tuple(args.question_ids), video_fps=args.video_fps,
            video_max_frames=args.video_max_frames, workers=args.workers,
            retries=args.retries,
            option_probabilities=not args.skip_option_probabilities,
            technical_smoke=args.technical_smoke, mitigation=args.mitigation,
            reasoning_max_tokens=args.reasoning_max_tokens,
        )
    if args.benchmark_command == "score-probabilities":
        from egoproof.benchmark.probabilities import score_probabilities
        return score_probabilities(
            args.run_dir, model=args.model, base_url=args.base_url, api_key=args.api_key,
            workers=args.workers, retries=args.retries, resume=args.resume,
            output_dir=args.output_dir, question_ids=args.question_ids,
        )
    if args.benchmark_command == "score-release":
        from egoproof.benchmark.release_scoring import score_release
        return score_release(args.run_dir, model=args.model, package=args.package,
                             bootstrap_iterations=args.bootstrap_iterations,
                             bootstrap_seed=args.bootstrap_seed, dca_registry=args.dca_registry)
    if args.benchmark_command == "compare-release":
        from egoproof.benchmark.release_scoring import compare_release
        return compare_release(
            args.left_run_dir, args.left_model, args.right_run_dir, args.right_model,
            package=args.package, output_dir=args.output_dir,
            iterations=args.bootstrap_iterations, seed=args.bootstrap_seed)
    from egoproof.benchmark.scoring import score_run
    return score_run(
        args.run_dir, bootstrap_iterations=args.bootstrap_iterations,
        bootstrap_seed=args.bootstrap_seed, model=args.model,
    )


def _inspect(args: argparse.Namespace) -> str:
    artifact_dir = Path(args.artifact_dir)
    if args.limit <= 0:
        raise ValueError("--limit must be greater than zero")
    if args.kind == "events" and (args.family or args.chain_layer):
        raise ValueError("--family and --chain-layer apply only to questions")

    events_path = artifact_dir / "events.jsonl"
    events = read_jsonl(events_path, EventRecord)
    if args.kind == "events":
        selected = [
            item for item in events
            if (not args.video_id or item.video_id == args.video_id)
            and (not args.record_id or item.event_id == args.record_id)
        ][:args.limit]
        if not selected:
            raise ValueError("No event records matched the requested filters")
        return render_events(selected, verbose=args.verbose, format=args.format)

    candidates_path = artifact_dir / "candidate_questions.jsonl"
    candidates = read_jsonl(candidates_path, QuestionRecord)
    selected = [
        item for item in candidates
        if (not args.video_id or item.video_id == args.video_id)
        and (not args.record_id or item.question_id == args.record_id)
        and (not args.family or item.family == args.family)
        and (not args.chain_layer or item.chain_layer == args.chain_layer)
    ][:args.limit]
    if not selected:
        raise ValueError("No candidate question records matched the requested filters")
    return render_candidates(
        selected, build_event_index(events), verbose=args.verbose, format=args.format
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scan_failed = False
    try:
        if args.command == "convert":
            result = convert_dataset(
                args.dataset, args.source, args.split, args.out,
                download_date=args.download_date,
                media_checksums=args.media_checksums,
            ).to_dict()
        elif args.command == "generate":
            records = generate_from_events(
                args.events, args.out,
                seed=args.seed, include_blocked=args.include_blocked,
            )
            result = {"candidate_questions": len(records), "output": args.out}
        elif args.command == "validate":
            result = validate_artifact_dir(args.artifact_dir)
            if not result["schema_valid"]:
                print(json.dumps(result, ensure_ascii=False, indent=2), file=sys.stderr)
                return 1
        elif args.command == "preflight":
            result = run_preflight(args.artifact_dir)
        elif args.command == "gate":
            gates = sorted({
                value.strip().upper()
                for value in args.gates.split(",")
                if value.strip()
            })
            result = run_admission_gates(args.artifact_dir, gates)
        elif args.command == "migrate":
            result = migrate_artifact(
                args.artifact_dir,
                args.out,
                benchmark_version=args.benchmark_version,
            )
        elif args.command == "inspect":
            rendered = _inspect(args)
            if args.out:
                output_path = Path(args.out)
                protected = {
                    (Path(args.artifact_dir) / "events.jsonl").resolve(),
                    (
                        Path(args.artifact_dir) / "candidate_questions.jsonl"
                    ).resolve(),
                }
                if output_path.resolve() in protected:
                    raise ValueError("--out may not overwrite a canonical JSONL artifact")
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(rendered, encoding="utf-8")
                print(f"Saved readable view to: {output_path}")
            else:
                print(rendered, end="")
            return 0
        elif args.command == "scan-microqr":
            from egoproof.adapters.egooops.microqr import run_microqr_scan

            result = run_microqr_scan(
                args.source,
                out_dir=args.out,
                task=args.task,
                video_id=args.video_id,
                fps=args.fps,
                workers=args.workers,
                ffmpeg_bin=args.ffmpeg,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            scan_failed = bool(result.get("failed", 0))
        elif args.command == "render-microqr-overlay":
            from egoproof.adapters.egooops.microqr_overlay import run_microqr_overlay
            result = run_microqr_overlay(
                args.source, sightings_dir=args.sightings_dir, out_dir=args.out,
                task=args.task, video_id=args.video_id, workers=args.workers,
                threads=args.threads, ffmpeg_bin=args.ffmpeg, ffprobe_bin=args.ffprobe,
                font_path=args.font, dry_run=args.dry_run, overwrite=args.overwrite,
                sample_per_task=args.sample_per_task,
                exclude_video_ids=tuple(args.exclude_video_id), report_path=args.report,
            )
            scan_failed = bool(result.get("failed", 0))
        elif args.command == "diagnostics":
            from egoproof.diagnostics.cli import dispatch
            result = dispatch(args)
            scan_failed = bool(result.get("failed", 0))
        elif args.command == "benchmark":
            result = _benchmark(args)
        else:
            result = build_dataset(
                args.dataset, args.source, args.split, args.out,
                seed=args.seed,
                include_blocked=args.include_blocked,
                download_date=args.download_date,
                media_checksums=args.media_checksums,
            )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 1 if scan_failed else 0
