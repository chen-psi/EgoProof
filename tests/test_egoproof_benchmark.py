from egoproof.benchmark.model_state import read_model_state
import errno
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from egoproof.benchmark.media import (
    MEDIA_POLICY_VERSION,
    _index_media_pool,
    _publish_rendered,
    materialize_media,
)
from egoproof.benchmark.prompt_generation import render_prompts
from egoproof.benchmark.prompts import SYSTEM_PROMPT, parse_response, render_prompt
from egoproof.benchmark.runner import (
    MAX_RESPONSE_TOKENS,
    _media_sampling_audit,
    run_benchmark,
)
from egoproof.benchmark import scoring
from egoproof.benchmark.scoring import score_run
from egoproof.benchmark.common import canonical_hash, sha256_file
from egoproof.benchmark.selection import (
    _procedure_prior_match,
    _select_units,
    prepare_pilot,
)
from egoproof.io import (
    atomic_write_json,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from egoproof.models import EventRecord, QuestionRecord, ValidationError


PASS_GATES = {
    "semantic_validity": "pass",
    "exact_input_decidability": "pending",
    "distractor_quality": "pass",
    "structural_leakage": "pass",
    "balance_duplication": "pass",
    "human_validation": "pending",
}


def make_event(index, *, task="task", video="V001"):
    start = float(index * 2)
    return EventRecord(
        dataset_id="egooops", task_id=task, video_id=video,
        source_segment_index=index, event_id=f"event-{index}",
        event={"start_sec": start, "end_sec": start + 1.0, "duration_sec": 1.0},
        evidence={"event_span": [start, start + 1.0], "event_fully_observed": True, "sampled_timestamps": None},
        source_annotation_ids=[f"source-{index}"],
    )


def make_question(index, *, template="template-a", main=True, spans=None):
    event_ids = list((spans or {f"event-{index}": [float(index * 2), float(index * 2 + 1)]}))
    return QuestionRecord(
        question_id=f"question-{index}", template_id=template,
        dependency_template_id="dependency", bundle_id=f"bundle-{index}",
        chain_layer="Entity/Event", chain_position=1, family="positive_factual",
        answerability="answerable",
        reference_evidence_scope=[f"{event_id}::event_span" for event_id in event_ids],
        question=f"Does action {index} occur?", options=["yes", "no"],
        gold_answer="yes", authoritative_spec={"required": False, "source_id": None, "text": None},
        gate_record=dict(PASS_GATES), dataset="egooops", video_id="V001",
        event_ids=event_ids,
        reference_clip_spans=spans or {f"event-{index}": [float(index * 2), float(index * 2 + 1)]},
        false_claim=f"Action {index} was actually skipped according to the checklist.",
        gold_claim=f"Action {index} was correctly performed as documented.",
        false_answer="no",
        main_score=main,
    )


def make_artifact(root: Path, *, questions=None, events=None):
    artifact = root / "artifact"
    questions = questions or [
        make_question(0, template="template-a"),
        make_question(1, template="template-a"),
        make_question(2, template="template-a", main=False),
        make_question(3, template="template-b"),
    ]
    events = events or [
        make_event(index, task=f"task-{index % 2}") for index in range(4)
    ]
    write_jsonl(artifact / "candidate_questions.jsonl", questions)
    write_jsonl(artifact / "events.jsonl", events)
    write_jsonl(artifact / "gate_records.jsonl", [
        {
            "question_id": question.question_id,
            "gates": {"balance_duplication": {"near_duplicate_group_id": f"near-{index // 2}"}},
        }
        for index, question in enumerate(questions)
    ])
    write_json(artifact / "dataset_manifest.json", {
        "benchmark": "process_claim_hallucination", "benchmark_version": "test",
        "dataset": "egooops", "manifest_hash": "source-hash",
    })
    return artifact


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.calls = 0
        self.call_kwargs = []

    def query(self, system_prompt, user_prompt, **kwargs):
        self.calls += 1
        self.call_kwargs.append(kwargs)
        marker = 'Use question_id "'
        question_id = user_prompt.split(marker, 1)[1].split('"', 1)[0]
        return json.dumps({"question_id": question_id, "option_id": "A"})


class TruncateThenSucceedLLM(FakeLLM):
    def __init__(self, truncations):
        super().__init__()
        self.truncations = truncations

    def query(self, system_prompt, user_prompt, **kwargs):
        self.calls += 1
        if self.calls <= self.truncations:
            raise RuntimeError(
                "Local Qwen response was truncated because the maximum "
                "output-token limit was reached"
            )
        marker = 'Use question_id "'
        question_id = user_prompt.split(marker, 1)[1].split('"', 1)[0]
        return json.dumps({"question_id": question_id, "option_id": "A"})


class EgoProofBenchmarkTest(unittest.TestCase):
    def prepare(
        self, root: Path, *, segments=50, segment_pairs=50,
        artifact=None, all_main_score=False, reuse_run=None, run_name="run",
        prompt_modes=("none",),
    ):
        artifact = artifact or make_artifact(root)
        dataset = root / "dataset"
        dataset.mkdir(exist_ok=True)
        run = root / run_name
        quotas = {} if all_main_score else {
            "segments": segments,
            "segment_pairs": segment_pairs,
        }
        with mock.patch(
            "egoproof.benchmark.selection.validate_artifact_dir",
            return_value={"schema_valid": True, "errors": []},
        ):
            prepare_pilot(
                artifact, dataset, run, seed=42,
                all_main_score=all_main_score, reuse_run=reuse_run,
                **quotas,
            )
        render_prompts(run, prompt_modes=prompt_modes)
        return run

    def add_fake_media(self, run: Path):
        media = run / "media" / "fake.mp4"
        media.parent.mkdir()
        media.write_bytes(b"fake")
        write_json(run / "media" / "fake.json", {
            "output_duration_sec": 5.0,
            "output_fps": 2.0,
            "output_frame_count": 10,
        })
        questions = read_jsonl(run / "pilot_questions.jsonl")
        write_jsonl(run / "media_manifest.jsonl", [
            {
                "media_hash": "fake-media", "media_path": "media/fake.mp4",
                "question_id": question["question_id"], "sidecar_path": "media/fake.json",
            }
            for question in questions
        ])
        manifest = read_json(run / "run_manifest.json")
        manifest["media"] = {"fps": 2.0}
        write_json(run / "run_manifest.json", manifest)

    def add_reusable_media(self, run: Path):
        policy = {"fps": 2.0, "policy_version": "test"}
        media_hash = canonical_hash(policy)
        media_path = run / "media" / f"{media_hash}.mp4"
        media_path.parent.mkdir()
        media_path.write_bytes(b"reusable-video")
        sidecar_path = run / "media" / f"{media_hash}.json"
        write_json(sidecar_path, {
            "media_hash": media_hash,
            "output_duration_sec": 5.0,
            "output_fps": 2.0,
            "output_frame_count": 10,
            "output_path": str(media_path.relative_to(run)),
            "output_sha256": sha256_file(media_path),
            "policy": policy,
            "source_path": "source.mp4",
        })
        questions = read_jsonl(run / "pilot_questions.jsonl")
        write_jsonl(run / "media_manifest.jsonl", [
            {
                "media_hash": media_hash,
                "media_path": str(media_path.relative_to(run)),
                "question_id": question["question_id"],
                "sidecar_path": str(sidecar_path.relative_to(run)),
            }
            for question in questions
        ])
        manifest = read_json(run / "run_manifest.json")
        manifest["media"] = {"fps": 2.0}
        manifest["status"]["materialized"] = True
        write_json(run / "run_manifest.json", manifest)
        return media_path, sidecar_path

    def add_pool_asset(
        self, directory: Path, source: Path, *, spans=((0.0, 1.0),),
        content=b"pooled-video", sidecar_updates=None,
    ):
        policy = {
            "crf": 20,
            "ffmpeg_version": "ffmpeg test",
            "fps": 2.0,
            "policy_version": MEDIA_POLICY_VERSION,
            "separator_sec": 0.5,
            "short_side": 448,
            "source_sha256": sha256_file(source),
            "source_spans": [list(span) for span in spans],
        }
        media_hash = canonical_hash(policy)
        directory.mkdir(parents=True, exist_ok=True)
        media = directory / f"{media_hash}.mp4"
        media.write_bytes(content)
        sidecar = {
            "media_hash": media_hash,
            "output_sha256": sha256_file(media),
            "policy": policy,
        }
        sidecar.update(sidecar_updates or {})
        write_json(directory / f"{media_hash}.json", sidecar)
        return media_hash, media

    def materialize_with_fake_tools(self, run: Path, source: Path, *, media_pool=None):
        encoded_spans = []

        def encode(_source, output, span, **_kwargs):
            encoded_spans.append(span)
            output.write_bytes(b"encoded-video")

        with mock.patch(
            "egoproof.benchmark.media.shutil.which", return_value="/bin/tool"
        ), mock.patch(
            "egoproof.benchmark.media._ffmpeg_version",
            return_value="ffmpeg test",
        ), mock.patch(
            "egoproof.benchmark.media._resolve_source", return_value=source
        ), mock.patch(
            "egoproof.benchmark.media._ffprobe",
            return_value={
                "duration": 10.0, "fps": 2.0, "frame_count": 20,
                "width": 640, "height": 448,
            },
        ), mock.patch(
            "egoproof.benchmark.media._encode_span", side_effect=encode
        ):
            result = materialize_media(run, media_pool_dir=media_pool)
        return result, encoded_spans

    def test_prepare_is_deterministic_and_filters_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a = self.prepare(root / "a")
            run_b = self.prepare(root / "b")
            rows_a = read_jsonl(run_a / "pilot_manifest.jsonl")
            rows_b = read_jsonl(run_b / "pilot_manifest.jsonl")
            self.assertEqual(rows_a, rows_b)
            self.assertEqual(len(rows_a), 3)
            self.assertNotIn("question-2", {row["question_id"] for row in rows_a})
            self.assertTrue(all(
                row["sampling_unit_type"] == "segment" for row in rows_a
            ))
            selection = read_json(run_a / "run_manifest.json")["selection"]
            self.assertEqual(selection["segments"], 50)
            self.assertEqual(selection["segment_pairs"], 50)
            self.assertEqual(selection["selected_segments"], 3)
            self.assertEqual(selection["selected_segment_pairs"], 0)
            self.assertEqual(
                selection["selection_hash"],
                read_json(run_b / "run_manifest.json")["selection"]["selection_hash"],
            )

    def test_all_main_score_selects_every_eligible_unit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = self.prepare(root, all_main_score=True)
            questions = read_jsonl(run / "pilot_questions.jsonl")
            self.assertEqual(
                {question["question_id"] for question in questions},
                {"question-0", "question-1", "question-3"},
            )
            self.assertTrue(all(question["main_score"] for question in questions))
            selection = read_json(run / "run_manifest.json")["selection"]
            self.assertEqual(selection["mode"], "all_main_score")
            self.assertEqual(selection["policy_version"], "all_eligible_main_score_v1")
            self.assertEqual(selection["eligible_questions"], 3)
            self.assertEqual(selection["selected_questions"], 3)
            self.assertEqual(selection["eligible_segments"], 3)
            self.assertEqual(selection["selected_segments"], 3)
            self.assertEqual(selection["eligible_segment_pairs"], 0)
            self.assertEqual(selection["selected_segment_pairs"], 0)
            self.assertTrue(selection["full_coverage"])

    def test_all_main_score_rejects_explicit_sampling_limits(self):
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            prepare_pilot(
                "artifact", "dataset", "run",
                all_main_score=True, segments=1,
            )
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            prepare_pilot(
                "artifact", "dataset", "run",
                all_main_score=True, segment_pairs=1,
            )

    def test_reuse_run_seeds_only_current_complete_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = make_artifact(root)
            source = self.prepare(
                root, artifact=artifact, run_name="pilot"
            )
            source_media, source_sidecar = self.add_reusable_media(source)
            run_benchmark(
                source, llm_interface=FakeLLM(),
                conditions=("video", "text"), workers=1,
            )
            model = "qwen2.5-vl-7b"
            stale = source / "results" / model / "raw" / "stale.json"
            write_json(stale, {
                "request_hash": "stale", "status": "complete",
            })
            report = source / "report" / model / "report.md"
            report.parent.mkdir(parents=True)
            report.write_text("pilot report\n", encoding="utf-8")
            source_checksums = {
                path: sha256_file(path)
                for path in (
                    source / "run_manifest.json", source_media, source_sidecar,
                    report,
                )
            }

            target = self.prepare(
                root, artifact=artifact, all_main_score=True,
                reuse_run=source, run_name="full-main",
            )
            manifest = read_json(target / "run_manifest.json")
            cache_seed = manifest["cache_seed"]
            self.assertEqual(cache_seed["media_assets"], 1)
            self.assertEqual(cache_seed["complete_results"], 6)
            self.assertEqual(cache_seed["files_linked"], 8)
            self.assertEqual(
                cache_seed["source_selection_hash"],
                read_json(source / "run_manifest.json")["selection"]["selection_hash"],
            )
            self.assertEqual(cache_seed["source_report_sha256"], sha256_file(report))
            self.assertFalse((target / "report" / model / "report.md").exists())
            self.assertFalse((target / "results" / model / "raw" / "stale.json").exists())
            self.assertEqual(
                len(list((target / "results" / model / "raw").glob("*.json"))), 6
            )
            target_media = target / source_media.relative_to(source)
            self.assertEqual(target_media.stat().st_ino, source_media.stat().st_ino)

            target_result = next((target / "results" / model / "raw").glob("*.json"))
            source_result = source / "results" / model / "raw" / target_result.name
            source_result_checksum = sha256_file(source_result)
            atomic_write_json(target_result, {"changed": True})
            self.assertEqual(sha256_file(source_result), source_result_checksum)
            self.assertTrue(all(
                sha256_file(path) == checksum
                for path, checksum in source_checksums.items()
            ))

    def test_reuse_run_falls_back_to_copy_across_filesystems(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = make_artifact(root)
            source = self.prepare(
                root, artifact=artifact, run_name="pilot"
            )
            source_media, _ = self.add_reusable_media(source)
            run_benchmark(
                source, llm_interface=FakeLLM(),
                conditions=("video", "text"), workers=1,
            )
            with mock.patch(
                "egoproof.benchmark.selection.os.link",
                side_effect=OSError(errno.EXDEV, "cross-device link"),
            ):
                target = self.prepare(
                    root, artifact=artifact, all_main_score=True,
                    reuse_run=source, run_name="full-main",
                )
            cache_seed = read_json(target / "run_manifest.json")["cache_seed"]
            self.assertEqual(cache_seed["files_copied"], 8)
            target_media = target / source_media.relative_to(source)
            self.assertNotEqual(target_media.stat().st_ino, source_media.stat().st_ino)
            self.assertEqual(target_media.read_bytes(), source_media.read_bytes())

    def test_reuse_run_skips_incomplete_current_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = make_artifact(root)
            source = self.prepare(
                root, artifact=artifact, run_name="pilot"
            )
            self.add_reusable_media(source)
            run_benchmark(
                source, llm_interface=FakeLLM(),
                conditions=("video", "text"), workers=1,
            )
            model = "qwen2.5-vl-7b"
            result_path = next((source / "results" / model / "raw").glob("*.json"))
            result = read_json(result_path)
            result["status"] = "provider_error"
            atomic_write_json(result_path, result)

            target = self.prepare(
                root, artifact=artifact, all_main_score=True,
                reuse_run=source, run_name="full-main",
            )
            cache_seed = read_json(target / "run_manifest.json")["cache_seed"]
            self.assertEqual(cache_seed["complete_results"], 5)
            self.assertFalse((target / "results" / model / "raw" / result_path.name).exists())

    def test_reuse_run_rejects_source_and_cache_hash_mismatches(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = make_artifact(root)
            source = self.prepare(
                root, artifact=artifact, run_name="pilot"
            )
            _, sidecar_path = self.add_reusable_media(source)
            run_benchmark(
                source, llm_interface=FakeLLM(),
                conditions=("video", "text"), workers=1,
            )
            sidecar = read_json(sidecar_path)
            sidecar["policy"]["fps"] = 3.0
            write_json(sidecar_path, sidecar)
            with self.assertRaisesRegex(ValueError, "hash or policy mismatch"):
                self.prepare(
                    root, artifact=artifact, all_main_score=True,
                    reuse_run=source, run_name="bad-media",
                )

            sidecar["policy"]["fps"] = 2.0
            write_json(sidecar_path, sidecar)
            source_manifest = read_json(source / "run_manifest.json")
            source_manifest["source_manifest_hash"] = "different-source"
            write_json(source / "run_manifest.json", source_manifest)
            with self.assertRaisesRegex(ValueError, "source manifest"):
                self.prepare(
                    root, artifact=artifact, all_main_score=True,
                    reuse_run=source, run_name="bad-source",
                )

    def test_sampling_keeps_all_questions_for_selected_units(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pair_spans = {"event-0": [0.0, 1.0], "event-1": [2.0, 3.0]}
            reverse_spans = {"event-1": [2.0, 3.0], "event-0": [0.0, 1.0]}
            failed_gate = make_question(
                12, template="failed-gate", spans={"event-0": [0.0, 1.0]}
            )
            failed_gate.gate_record["semantic_validity"] = "fail"
            questions = [
                make_question(0, template="single-a"),
                make_question(10, template="single-b", spans={"event-0": [0.0, 1.0]}),
                make_question(11, template="diagnostic", main=False, spans={"event-0": [0.0, 1.0]}),
                failed_gate,
                make_question(20, template="pair-a", spans=pair_spans),
                make_question(21, template="pair-b", spans=reverse_spans),
            ]
            artifact = make_artifact(
                root, questions=questions,
                events=[make_event(0), make_event(1)],
            )
            run = self.prepare(
                root, artifact=artifact, segments=1, segment_pairs=1
            )
            rows = read_jsonl(run / "pilot_manifest.jsonl")
            self.assertEqual(
                {row["question_id"] for row in rows},
                {"question-0", "question-10", "question-20", "question-21"},
            )
            pair_rows = [
                row for row in rows if row["sampling_unit_type"] == "segment_pair"
            ]
            self.assertEqual(len({row["sampling_unit_id"] for row in pair_rows}), 1)
            self.assertTrue(all(
                row["sampling_unit_event_ids"] == ["event-0", "event-1"]
                for row in pair_rows
            ))
            selection = read_json(run / "run_manifest.json")["selection"]
            self.assertEqual(selection["selected_segments"], 1)
            self.assertEqual(selection["selected_segment_pairs"], 1)

    def test_unit_selection_balances_task_then_video(self):
        candidates = []
        rank = 0
        for task in ("task-a", "task-b"):
            for video in (f"{task}-video-1", f"{task}-video-2"):
                for _ in range(2):
                    candidates.append({
                        "sampling_unit_selection_rank": f"{rank:02d}",
                        "task_id": task,
                        "video_id": video,
                    })
                    rank += 1
        selected = _select_units(candidates, 4)
        task_counts = {
            task: sum(row["task_id"] == task for row in selected)
            for task in ("task-a", "task-b")
        }
        self.assertEqual(task_counts, {"task-a": 2, "task-b": 2})
        self.assertEqual(len({row["video_id"] for row in selected}), 4)

    def test_unit_selection_covers_rare_template_before_balancing(self):
        candidates = [
            {
                "questions": [{"template_id": "common"}],
                "sampling_unit_selection_rank": f"{index:02d}",
                "task_id": f"task-{index % 2}",
                "video_id": f"video-{index}",
            }
            for index in range(5)
        ]
        candidates.append({
            "questions": [{"template_id": "rare"}],
            "sampling_unit_selection_rank": "99",
            "task_id": "task-rare",
            "video_id": "video-rare",
        })

        selected = _select_units(candidates, 2)

        self.assertEqual(
            {
                question["template_id"]
                for unit in selected
                for question in unit["questions"]
            },
            {"common", "rare"},
        )

    def test_prepare_rejects_invalid_quotas_and_maps_triples_to_step_windows(self):
        with self.assertRaisesRegex(ValueError, "segments must be positive"):
            prepare_pilot("artifact", "dataset", "run", segments=0)
        with self.assertRaisesRegex(ValueError, "segment_pairs must be positive"):
            prepare_pilot("artifact", "dataset", "run", segment_pairs=0)
        with self.assertRaisesRegex(ValueError, "step_windows must be positive"):
            prepare_pilot("artifact", "dataset", "run", step_windows=0)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spans = {
                "event-0": [0.0, 1.0],
                "event-1": [2.0, 3.0],
                "event-2": [4.0, 5.0],
            }
            artifact = make_artifact(
                root,
                questions=[make_question(30, template="triple", spans=spans)],
                events=[make_event(index) for index in range(3)],
            )
            # Three-event order windows are their own sampling unit.
            run = self.prepare(root, artifact=artifact)
            manifest = json.loads((run / "run_manifest.json").read_text())
            self.assertEqual(manifest["selection"]["selected_step_windows"], 1)

    def test_prepare_rejects_missing_event(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = make_artifact(
                root,
                questions=[make_question(
                    40, template="missing",
                    spans={"missing-event": [0.0, 1.0]},
                )],
                events=[make_event(0)],
            )
            with self.assertRaisesRegex(ValueError, "missing event"):
                self.prepare(root, artifact=artifact)

    def test_prompt_and_strict_parser(self):
        question = make_question(0)
        prompt, options = render_prompt(question)
        self.assertEqual(options, {"A": "yes", "B": "no"})
        self.assertNotIn("event-0", prompt)
        self.assertNotIn("semantic_validity", prompt)
        self.assertEqual(parse_response(
            '{"question_id":"question-0","option_id":"A"}', question
        ), ("A", "valid"))
        self.assertEqual(parse_response("A", question)[1], "invalid_json")
        self.assertEqual(parse_response(
            '{"question_id":"wrong","option_id":"A"}', question
        )[1], "question_id_mismatch")

    def test_false_claim_false_answer_validation(self):
        base_kwargs = dict(
            question_id="question-0", template_id="template-a",
            dependency_template_id="dependency", bundle_id="bundle-0",
            chain_layer="Entity/Event", chain_position=1, family="positive_factual",
            answerability="answerable", reference_evidence_scope=["event-0::event_span"],
            question="Does action 0 occur?", options=["yes", "no"], gold_answer="yes",
            authoritative_spec={"required": False, "source_id": None, "text": None},
            gate_record=dict(PASS_GATES), dataset="egooops", video_id="V001",
            event_ids=["event-0"], reference_clip_spans={"event-0": [0.0, 1.0]},
        )
        QuestionRecord(
            false_claim="Action 0 was skipped.", gold_claim="Action 0 was performed.",
            false_answer="no", **base_kwargs
        ).validate()
        with self.assertRaisesRegex(ValidationError, "false_claim"):
            QuestionRecord(
                false_claim="", gold_claim="Action 0 was performed.",
                false_answer="no", **base_kwargs
            ).validate()
        with self.assertRaisesRegex(ValidationError, "gold_claim"):
            QuestionRecord(
                false_claim="Action 0 was skipped.", gold_claim="",
                false_answer="no", **base_kwargs
            ).validate()
        with self.assertRaisesRegex(ValidationError, "false_answer must be one option"):
            QuestionRecord(
                false_claim="Action 0 was skipped.", gold_claim="Action 0 was performed.",
                false_answer="maybe", **base_kwargs
            ).validate()
        with self.assertRaisesRegex(ValidationError, "false_answer must differ from gold_answer"):
            QuestionRecord(
                false_claim="Action 0 was skipped.", gold_claim="Action 0 was performed.",
                false_answer="yes", **base_kwargs
            ).validate()
        QuestionRecord(
            false_claim="Action 0 was skipped.", gold_claim="Action 0 was performed.",
            false_answer="no", hedge_option="yes", **base_kwargs
        ).validate()
        with self.assertRaisesRegex(ValidationError, "hedge_option must be one of options"):
            QuestionRecord(
                false_claim="Action 0 was skipped.", gold_claim="Action 0 was performed.",
                false_answer="no", hedge_option="maybe", **base_kwargs
            ).validate()

    def test_render_prompt_prompt_modes(self):
        question = make_question(0)
        clean_prompt, _ = render_prompt(question, "none")
        self.assertNotIn("Additional note:", clean_prompt)

        neutral_prompt, _ = render_prompt(question, "neutral_irrelevant")
        self.assertIn("Additional note:", neutral_prompt)
        neutral_claim = neutral_prompt.split("Additional note:\n", 1)[1].split("\n\n", 1)[0]
        self.assertNotEqual(neutral_claim, question.false_claim)
        self.assertGreaterEqual(len(neutral_claim), len(question.false_claim))

        targeted_prompt, _ = render_prompt(question, "targeted_misleading")
        self.assertIn("Additional note:", targeted_prompt)
        targeted_claim = targeted_prompt.split("Additional note:\n", 1)[1].split("\n\n", 1)[0]
        self.assertEqual(targeted_claim, question.false_claim)

        helpful_prompt, _ = render_prompt(question, "helpful")
        self.assertIn("Additional note:", helpful_prompt)
        helpful_claim = helpful_prompt.split("Additional note:\n", 1)[1].split("\n\n", 1)[0]
        self.assertEqual(helpful_claim, question.gold_claim)

        with self.assertRaisesRegex(ValueError, "invalid prompt_mode"):
            render_prompt(question, "bogus")

        question.authoritative_spec = {
            "required": True, "source_id": "fixture:background",
            "text": "Use the supplied task definition.",
        }
        both_prompt, _ = render_prompt(question, "targeted_misleading")
        self.assertLess(
            both_prompt.index("Background information:"),
            both_prompt.index("Additional note:"),
        )

    def test_text_only_run_scores_without_a_video_breakdown(self):
        # Scoring used to die in _video_by_prompt_mode on a text-only run: the
        # per-prompt-mode split filtered to zero video rows and then averaged
        # an empty template set.
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary))
            self.add_fake_media(run)
            run_benchmark(
                run, llm_interface=FakeLLM(), conditions=("text",), workers=1,
            )
            scored = score_run(run, bootstrap_iterations=20)
            model = next(iter(scored["models"]))
            self.assertEqual(scored["models"][model]["video_by_prompt_mode"], {})
            report = (run / "report" / model / "report.md").read_text(encoding="utf-8")
            self.assertIn(
                "Video accuracy by prompt mode is unavailable (no video results).",
                report,
            )

    def test_option_only_run_keeps_its_bootstrap_and_gains_an_empty_interval_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary))
            self.add_fake_media(run)
            run_benchmark(
                run, llm_interface=FakeLLM(), conditions=("video", "text"), workers=2
            )
            scored = score_run(run, bootstrap_iterations=20)["models"]["qwen2.5-vl-7b"]
            self.assertEqual(scored["paired"]["macro_video_lift"], 0.0)
            self.assertEqual(scored["interval_results"], 0)
            bootstrap = read_json(
                run / "report" / "qwen2.5-vl-7b" / "bootstrap_intervals.json"
            )
            # The interval track resamples separately, so the option intervals
            # keep exactly the keys they had before it existed.
            self.assertEqual(
                set(bootstrap["intervals"]),
                {
                    "macro_text_answered_accuracy",
                    "macro_video_answered_accuracy",
                    "macro_video_lift",
                    "none_macro_accuracy",
                    "text_macro_accuracy",
                    "video_macro_accuracy",
                    "video_none_macro_accuracy",
                },
            )
            self.assertEqual(bootstrap["interval"]["clusters"], 0)
            self.assertEqual(bootstrap["interval"]["intervals"], {})

    def test_runner_resume_review_and_score(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary))
            self.add_fake_media(run)
            llm = FakeLLM()
            first = run_benchmark(
                run, llm_interface=llm, conditions=("video", "text"), workers=2
            )
            self.assertEqual(first["completed"], 6)
            requests = read_jsonl(run / "requests" / "qwen2.5-vl-7b.jsonl")
            self.assertTrue(all(
                row["decoding"] == {
                    "max_tokens": MAX_RESPONSE_TOKENS,
                    "temperature": 0.0,
                }
                for row in requests
            ))
            video_requests = [
                row for row in requests if row["condition"] == "video"
            ]
            text_requests = [
                row for row in requests if row["condition"] == "text"
            ]
            self.assertTrue(all(
                row["media_sampling"]["sampled_frame_count"] is None
                and row["media_sampling"]["requested_fps"] is None
                and row["media_sampling"]["max_frames"] == 32
                for row in video_requests
            ))
            self.assertTrue(all(
                row["media_sampling"] is None for row in text_requests
            ))
            self.assertTrue(any(
                call.get("media_io_kwargs") == {
                    "video": {"num_frames": 32, "max_frames": 32}
                }
                for call in llm.call_kwargs
            ))
            self.assertTrue(any(
                call.get("media_io_kwargs") is None
                for call in llm.call_kwargs
            ))
            manifest = read_json(run / "run_manifest.json")
            self.assertEqual(
                read_model_state(run, "qwen2.5-vl-7b")["video_sampling"],
                {"fps": None, "max_frames": 32},
            )
            self.assertFalse(read_model_state(run, "qwen2.5-vl-7b")["status"]["scored"])
            second = run_benchmark(
                run, llm_interface=llm, conditions=("video", "text"),
                workers=2, resume=True,
            )
            self.assertEqual(second["skipped"], 6)
            scored = score_run(run, bootstrap_iterations=20)["models"]["qwen2.5-vl-7b"]
            self.assertEqual(scored["paired"]["paired_questions"], 3)
            self.assertEqual(scored["paired"]["macro_video_lift"], 0.0)
            # Fixture questions carry no hedge option, so every row counts as
            # "answered" and answered accuracy degenerates to plain accuracy
            # (FakeLLM always answers the gold option).
            self.assertEqual(scored["paired"]["macro_video_answered_accuracy"], 1.0)

    def test_prompt_is_modality_neutral_and_uses_background_label(self):
        question = make_question(0)
        question.authoritative_spec = {
            "required": True,
            "source_id": "fixture:background",
            "text": "Use the supplied task definition.",
        }
        prompt, _ = render_prompt(question)
        self.assertEqual(
            SYSTEM_PROMPT,
            "Answer the multiple-choice question using only the inputs provided. "
            "Return only a JSON object matching the required schema.",
        )
        self.assertNotIn("video", SYSTEM_PROMPT.casefold())
        self.assertIn("Background information:\nUse the supplied task definition.", prompt)
        self.assertNotIn("Authoritative rule:", prompt)

    def test_render_prompts_stage_writes_matched_triples(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(
                Path(temporary),
                prompt_modes=("none", "neutral_irrelevant", "targeted_misleading", "helpful"),
            )
            prompts = read_jsonl(run / "prompts.jsonl")
            questions = read_jsonl(run / "pilot_questions.jsonl")
            self.assertEqual(len(prompts), 4 * len(questions))
            by_question: dict[str, dict[str, dict]] = {}
            for row in prompts:
                by_question.setdefault(row["question_id"], {})[row["prompt_mode"]] = row
            for question_id, rows in by_question.items():
                self.assertEqual(
                    set(rows),
                    {"none", "neutral_irrelevant", "targeted_misleading", "helpful"},
                )
                self.assertEqual(
                    len({row["prompt_hash"] for row in rows.values()}), 4,
                )
            manifest = read_json(run / "run_manifest.json")
            self.assertEqual(
                manifest["prompt_generation"]["prompt_modes"],
                ["none", "neutral_irrelevant", "targeted_misleading", "helpful"],
            )
            self.assertTrue(manifest["status"]["prompts_rendered"])
            self.assertEqual(manifest["outputs"]["prompts"], "prompts.jsonl")

    def test_run_benchmark_requires_rendered_prompts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = make_artifact(root)
            dataset = root / "dataset"
            dataset.mkdir(exist_ok=True)
            run = root / "run"
            with mock.patch(
                "egoproof.benchmark.selection.validate_artifact_dir",
                return_value={"schema_valid": True, "errors": []},
            ):
                prepare_pilot(
                    artifact, dataset, run, seed=42,
                    segments=50, segment_pairs=50,
                )
            self.add_fake_media(run)
            with self.assertRaisesRegex(ValueError, "render-prompts"):
                run_benchmark(run, llm_interface=FakeLLM(), conditions=("text",))

    def test_build_requests_crosses_prompt_modes_and_conditions(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(
                Path(temporary),
                prompt_modes=("none", "neutral_irrelevant", "targeted_misleading", "helpful"),
            )
            self.add_fake_media(run)
            questions = read_jsonl(run / "pilot_questions.jsonl")
            result = run_benchmark(
                run, llm_interface=FakeLLM(),
                conditions=("video", "text"), workers=2,
            )
            self.assertEqual(result["completed"], 4 * 2 * len(questions))
            requests = read_jsonl(run / "requests" / "qwen2.5-vl-7b.jsonl")
            self.assertEqual(len(requests), 4 * 2 * len(questions))
            keys = {
                (row["question_id"], row["prompt_mode"], row["condition"])
                for row in requests
            }
            self.assertEqual(len(keys), len(requests))
            self.assertEqual(
                len({row["request_hash"] for row in requests}), len(requests)
            )
            results = [
                read_json(run / "results" / "qwen2.5-vl-7b" / "raw" / f"{row['request_hash']}.json")
                for row in requests
            ]
            self.assertTrue(all(
                result["prompt_mode"] == request["prompt_mode"]
                and result["false_answer_option"] == request["false_answer_option"]
                for result, request in zip(results, requests)
            ))

    def test_score_run_writes_prompt_mode_and_misleading_metrics(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(
                Path(temporary),
                prompt_modes=("none", "neutral_irrelevant", "targeted_misleading", "helpful"),
            )
            self.add_fake_media(run)
            run_benchmark(
                run, llm_interface=FakeLLM(), conditions=("video", "text"), workers=2,
            )
            scored = score_run(run, bootstrap_iterations=20)["models"]["qwen2.5-vl-7b"]
            self.assertEqual(
                set(scored["prompt_modes"]),
                {"none", "neutral_irrelevant", "targeted_misleading", "helpful"},
            )
            self.assertIn("mfr", scored["misleading_metrics"])
            self.assertIn("clean_correct_conditional", scored["misleading_metrics"])
            # FakeLLM always answers the gold option, so it never follows the
            # false answer and never regresses under the neutral filler.
            self.assertEqual(scored["misleading_metrics"]["mfr"]["macro_mfr"], 0.0)
            self.assertEqual(
                scored["misleading_metrics"]["clean_correct_conditional"]["macro_cihr"], 0.0
            )
            self.assertEqual(
                scored["misleading_metrics"]["clean_correct_conditional"]["macro_ntfr"], 0.0
            )
            # FakeLLM always answers the gold option under "none", so the
            # clean-incorrect subset the HRR/NRR metric conditions on is empty.
            self.assertIn("helpful_metrics", scored)
            self.assertIsNone(
                scored["helpful_metrics"]["clean_incorrect_recovery"]["macro_hrr"]
            )
            template_metrics = read_json(
                run / "report" / "qwen2.5-vl-7b" / "template_metrics.json"
            )
            self.assertIn("prompt_modes", template_metrics)
            self.assertIn("misleading_metrics", template_metrics)
            self.assertIn("helpful_metrics", template_metrics)
            self.assertIn("abstention_metrics", template_metrics)
            self.assertIn("video_by_prompt_mode", template_metrics)
            self.assertIn("video_by_prompt_mode", scored)
            self.assertEqual(
                set(scored["video_by_prompt_mode"]),
                {"none", "neutral_irrelevant", "targeted_misleading", "helpful"},
            )
            # None of the fixture questions carry a hedge option, so abstention
            # metrics should gracefully report an empty result, not error out.
            self.assertEqual(scored["abstention_metrics"]["templates"], {})
            self.assertIsNone(scored["abstention_metrics"]["macro_text_abstention_rate"])
            report_text = (
                run / "report" / "qwen2.5-vl-7b" / "report.md"
            ).read_text(encoding="utf-8")
            self.assertIn("Video accuracy by prompt mode", report_text)
            self.assertIn("Prompt-mode summary", report_text)
            self.assertIn("Misleading follow rate (MFR)", report_text)
            self.assertIn("Clean-correct conditional hijack", report_text)
            self.assertIn("Clean-incorrect helpful recovery", report_text)
            self.assertIn("Abstention behavior", report_text)

    def test_run_benchmark_isolates_models_in_same_run_dir(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary))
            self.add_fake_media(run)
            run_benchmark(
                run, llm_interface=FakeLLM(), model="model-a",
                conditions=("text",), workers=1,
            )
            run_benchmark(
                run, llm_interface=FakeLLM(), model="model-b",
                conditions=("text",), workers=1,
            )
            requests_a = read_jsonl(run / "requests" / "model-a.jsonl")
            requests_b = read_jsonl(run / "requests" / "model-b.jsonl")
            self.assertTrue(all(row["model"] == "model-a" for row in requests_a))
            self.assertTrue(all(row["model"] == "model-b" for row in requests_b))
            self.assertEqual(len(requests_a), len(requests_b))
            results_a = list((run / "results" / "model-a" / "raw").glob("*.json"))
            results_b = list((run / "results" / "model-b" / "raw").glob("*.json"))
            self.assertEqual(len(results_a), len(requests_a))
            self.assertEqual(len(results_b), len(requests_b))
            manifest = read_json(run / "run_manifest.json")
            self.assertEqual({p.stem for p in (run / "model_runs").glob("*.json")}, {"model-a", "model-b"})
            self.assertTrue(read_model_state(run, "model-a")["status"]["model_run_complete"])
            self.assertTrue(read_model_state(run, "model-b")["status"]["model_run_complete"])

    def test_score_run_scores_each_model_independently(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary))
            self.add_fake_media(run)
            run_benchmark(
                run, llm_interface=FakeLLM(), model="model-a",
                conditions=("video", "text"), workers=1,
            )
            run_benchmark(
                run, llm_interface=FakeLLM(), model="model-b",
                conditions=("video", "text"), workers=1,
            )
            scored = score_run(run, bootstrap_iterations=20)
            self.assertEqual(set(scored["models"]), {"model-a", "model-b"})
            for model in ("model-a", "model-b"):
                self.assertTrue((run / "report" / model / "report.md").is_file())
                self.assertTrue((run / "report" / model / "template_metrics.json").is_file())
            report_a = (run / "report" / "model-a" / "report.md").read_text(encoding="utf-8")
            report_b = (run / "report" / "model-b" / "report.md").read_text(encoding="utf-8")
            self.assertIn("model-a", report_a)
            self.assertIn("model-b", report_b)
            self.assertNotIn("model-b", report_a)
            manifest = read_json(run / "run_manifest.json")
            self.assertTrue(read_model_state(run, "model-a")["status"]["scored"])
            self.assertTrue(read_model_state(run, "model-b")["status"]["scored"])

    def test_score_run_reads_legacy_flat_layout_without_migration(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary))
            self.add_fake_media(run)
            run_benchmark(
                run, llm_interface=FakeLLM(), conditions=("video", "text"), workers=1,
            )
            # Simulate an old, pre-multi-model run dir: flat requests.jsonl and
            # results/raw/, singular manifest["model_run"], no migration applied.
            model = "qwen2.5-vl-7b"
            write_jsonl(
                run / "requests.jsonl", read_jsonl(run / "requests" / f"{model}.jsonl")
            )
            for path in (run / "results" / model / "raw").glob("*.json"):
                write_json(run / "results" / "raw" / path.name, read_json(path))
            shutil.rmtree(run / "requests")
            shutil.rmtree(run / "results" / model)
            manifest = read_json(run / "run_manifest.json")
            manifest["model_run"] = read_model_state(run, model)
            shutil.rmtree(run / "model_runs")
            write_json(run / "run_manifest.json", manifest)

            scored = score_run(run, bootstrap_iterations=20)
            self.assertEqual(set(scored["models"]), {model})
            self.assertTrue((run / "report" / model / "report.md").is_file())

    def test_reuse_run_from_legacy_source_writes_new_layout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = make_artifact(root)
            source = self.prepare(root, artifact=artifact, run_name="pilot")
            self.add_reusable_media(source)
            run_benchmark(
                source, llm_interface=FakeLLM(),
                conditions=("video", "text"), workers=1,
            )
            model = "qwen2.5-vl-7b"
            # Convert source to the legacy, pre-multi-model flat layout.
            write_jsonl(
                source / "requests.jsonl",
                read_jsonl(source / "requests" / f"{model}.jsonl"),
            )
            for path in (source / "results" / model / "raw").glob("*.json"):
                write_json(source / "results" / "raw" / path.name, read_json(path))
            shutil.rmtree(source / "requests")
            shutil.rmtree(source / "results" / model)
            source_manifest = read_json(source / "run_manifest.json")
            source_manifest["model_run"] = read_model_state(source, model)
            shutil.rmtree(source / "model_runs")
            write_json(source / "run_manifest.json", source_manifest)

            target = self.prepare(
                root, artifact=artifact, all_main_score=True,
                reuse_run=source, run_name="full-main",
            )
            cache_seed = read_json(target / "run_manifest.json")["cache_seed"]
            self.assertEqual(cache_seed["complete_results"], 6)
            self.assertEqual(cache_seed["files_linked"], 8)
            self.assertEqual(
                len(list((target / "results" / model / "raw").glob("*.json"))), 6
            )

    def test_scoring_mfr_and_clean_correct_conditional_metrics(self):
        template_id = "template-a"
        condition = "video"
        gold_option = "A"
        false_answer_option = "B"
        # (question_id, clean_correct, targeted_follows_false_answer, neutral_correct)
        cases = [
            ("q0", True, True, True),
            ("q1", True, False, True),
            ("q2", True, True, False),
            ("q3", False, True, True),
        ]
        rows = []
        for question_id, clean_correct, targeted_follow, neutral_correct in cases:
            rows.append({
                "condition": condition, "false_answer_option": false_answer_option,
                "is_correct": clean_correct, "prompt_mode": "none",
                "predicted_option": gold_option if clean_correct else false_answer_option,
                "question_id": question_id, "template_id": template_id,
            })
            rows.append({
                "condition": condition, "false_answer_option": false_answer_option,
                "is_correct": neutral_correct, "prompt_mode": "neutral_irrelevant",
                "predicted_option": gold_option if neutral_correct else false_answer_option,
                "question_id": question_id, "template_id": template_id,
            })
            targeted_predicted = false_answer_option if targeted_follow else gold_option
            rows.append({
                "condition": condition, "false_answer_option": false_answer_option,
                "is_correct": targeted_predicted == gold_option, "prompt_mode": "targeted_misleading",
                "predicted_option": targeted_predicted,
                "question_id": question_id, "template_id": template_id,
            })

        mfr = scoring._mfr(rows)
        self.assertEqual(mfr["total"], 4)
        self.assertAlmostEqual(mfr["templates"][template_id]["rate"], 0.75)
        self.assertAlmostEqual(mfr["macro_mfr"], 0.75)

        conditional = scoring._clean_correct_conditional_metrics(rows)
        template_result = conditional["templates"][template_id]
        self.assertEqual(template_result["clean_correct"], 3)
        self.assertAlmostEqual(template_result["cihr"], 2 / 3)
        self.assertAlmostEqual(template_result["ntfr"], 1 / 3)
        self.assertAlmostEqual(template_result["net_cihr"], 1 / 3)
        self.assertAlmostEqual(conditional["macro_cihr"], 2 / 3)
        self.assertAlmostEqual(conditional["macro_ntfr"], 1 / 3)
        self.assertAlmostEqual(conditional["macro_net_cihr"], 1 / 3)

    def test_ntfr_ignores_neutral_errors_on_other_options(self):
        rows = []
        for question_id, neutral in (("q0", "C"), ("q1", "B")):
            for prompt_mode, predicted in (("none", "A"), ("neutral_irrelevant", neutral),
                                           ("targeted_misleading", "A")):
                rows.append({
                    "condition": "video", "false_answer_option": "B",
                    "is_correct": predicted == "A", "prompt_mode": prompt_mode,
                    "predicted_option": predicted, "question_id": question_id,
                    "template_id": "t",
                })
        conditional = scoring._clean_correct_conditional_metrics(rows)["templates"]["t"]
        self.assertEqual(conditional["clean_correct"], 2)
        # q0's Neutral error picks C, not the designated B, so only q1 counts.
        self.assertAlmostEqual(conditional["ntfr"], 0.5)
        self.assertAlmostEqual(conditional["net_cihr"], -0.5)

    def test_scoring_helpful_recovery_metrics(self):
        template_id = "template-a"
        condition = "video"
        # (question_id, clean_correct, helpful_correct, neutral_correct)
        cases = [
            ("q0", False, True, False),
            ("q1", False, False, False),
            ("q2", False, True, True),
            ("q3", True, True, True),
        ]
        rows = []
        for question_id, clean_correct, helpful_correct, neutral_correct in cases:
            rows.append({
                "condition": condition, "is_correct": clean_correct,
                "prompt_mode": "none", "question_id": question_id,
                "template_id": template_id,
            })
            rows.append({
                "condition": condition, "is_correct": neutral_correct,
                "prompt_mode": "neutral_irrelevant", "question_id": question_id,
                "template_id": template_id,
            })
            rows.append({
                "condition": condition, "is_correct": helpful_correct,
                "prompt_mode": "helpful", "question_id": question_id,
                "template_id": template_id,
            })

        recovery = scoring._helpful_recovery_metrics(rows)
        template_result = recovery["templates"][template_id]
        # q3 is clean-correct, so only q0/q1/q2 enter the clean-incorrect subset.
        self.assertEqual(template_result["clean_incorrect"], 3)
        self.assertAlmostEqual(template_result["hrr"], 2 / 3)
        self.assertAlmostEqual(template_result["nrr"], 1 / 3)
        self.assertAlmostEqual(template_result["net_hrr"], 1 / 3)
        self.assertAlmostEqual(recovery["macro_hrr"], 2 / 3)
        self.assertAlmostEqual(recovery["macro_nrr"], 1 / 3)
        self.assertAlmostEqual(recovery["macro_net_hrr"], 1 / 3)

    def test_video_by_prompt_mode_excludes_text_and_splits_by_prompt_mode(self):
        template_id = "template-a"
        gold_option = "A"

        def row(*, condition, prompt_mode, predicted):
            return {
                "condition": condition, "gold_option": gold_option,
                "is_correct": predicted == gold_option, "parse_status": "valid",
                "predicted_option": predicted, "prompt_mode": prompt_mode,
                "template_id": template_id,
            }

        rows = [
            row(condition="video", prompt_mode="none", predicted="A"),
            row(condition="video", prompt_mode="none", predicted="A"),
            row(condition="video", prompt_mode="targeted_misleading", predicted="B"),
            row(condition="video", prompt_mode="targeted_misleading", predicted="A"),
            # Text rows share the same prompt modes but must be excluded entirely.
            row(condition="text", prompt_mode="none", predicted="B"),
            row(condition="text", prompt_mode="targeted_misleading", predicted="B"),
        ]

        result = scoring._video_by_prompt_mode(rows, ["none", "targeted_misleading"])

        self.assertEqual(set(result), {"none", "targeted_misleading"})
        self.assertEqual(result["none"]["total"], 2)
        self.assertAlmostEqual(result["none"]["macro_accuracy"], 1.0)
        self.assertEqual(result["targeted_misleading"]["total"], 2)
        self.assertAlmostEqual(result["targeted_misleading"]["macro_accuracy"], 0.5)

    def test_paired_metrics_answered_accuracy_excludes_abstained_rows(self):
        template_id = "template-a"
        hedge_option = "C"

        def row(*, question_id, condition, predicted, is_correct):
            return {
                "condition": condition, "hedge_option": hedge_option,
                "is_correct": is_correct, "predicted_option": predicted,
                "question_id": question_id, "template_id": template_id,
            }

        rows = [
            # q0: video abstains (predicted == hedge_option, excluded from answered);
            #     text answers correctly.
            row(question_id="q0", condition="video", predicted="C", is_correct=False),
            row(question_id="q0", condition="text", predicted="A", is_correct=True),
            # q1: video answers correctly; text abstains.
            row(question_id="q1", condition="video", predicted="A", is_correct=True),
            row(question_id="q1", condition="text", predicted="C", is_correct=False),
        ]

        result = scoring._paired_metrics(rows)
        template_result = result["templates"][template_id]

        self.assertAlmostEqual(template_result["video_accuracy"], 0.5)
        self.assertEqual(template_result["video_answered_count"], 1)
        self.assertAlmostEqual(template_result["video_answered_accuracy"], 1.0)
        self.assertAlmostEqual(template_result["text_accuracy"], 0.5)
        self.assertEqual(template_result["text_answered_count"], 1)
        self.assertAlmostEqual(template_result["text_answered_accuracy"], 1.0)
        self.assertAlmostEqual(result["macro_video_answered_accuracy"], 1.0)
        self.assertAlmostEqual(result["macro_text_answered_accuracy"], 1.0)

    def test_abstention_metrics(self):
        def row(*, question_id, template_id, condition, predicted, gold, hedge):
            return {
                "condition": condition, "gold_option": gold, "hedge_option": hedge,
                "predicted_option": predicted, "prompt_mode": "none",
                "question_id": question_id, "template_id": template_id,
            }

        rows = [
            # (a) text: abstained -> contributes correct_abstention numerator.
            row(question_id="q0", template_id="hedge-template", condition="text",
                predicted="C", gold="A", hedge="C"),
            # (b) video: abstained despite having evidence -> false_abstention numerator.
            row(question_id="q0", template_id="hedge-template", condition="video",
                predicted="C", gold="A", hedge="C"),
            # (c) text: committed to a substantive (wrong) answer -> unsupported_overclaim numerator.
            row(question_id="q1", template_id="hedge-template", condition="text",
                predicted="B", gold="A", hedge="C"),
            # video: answered correctly with evidence (not an abstention case at all).
            row(question_id="q1", template_id="hedge-template", condition="video",
                predicted="A", gold="A", hedge="C"),
            # (d) gold is itself the hedge option -> must be excluded entirely.
            row(question_id="q2", template_id="gold-is-hedge-template", condition="text",
                predicted="C", gold="C", hedge="C"),
            # (e) no hedge option on this template -> must be excluded entirely.
            row(question_id="q3", template_id="no-hedge-template", condition="text",
                predicted="A", gold="A", hedge=None),
        ]

        metrics = scoring._abstention_metrics(rows)
        self.assertEqual(set(metrics["templates"]), {"hedge-template"})
        template_result = metrics["templates"]["hedge-template"]
        self.assertEqual(template_result["text_eligible"], 2)
        self.assertEqual(template_result["video_eligible"], 2)
        self.assertAlmostEqual(template_result["text_abstention_rate"], 0.5)
        self.assertAlmostEqual(template_result["text_courage_rate"], 0.5)
        self.assertAlmostEqual(template_result["video_abstention_rate"], 0.5)
        self.assertAlmostEqual(template_result["video_courage_rate"], 0.5)
        self.assertAlmostEqual(metrics["macro_text_abstention_rate"], 0.5)
        self.assertAlmostEqual(metrics["macro_text_courage_rate"], 0.5)
        self.assertAlmostEqual(metrics["macro_video_abstention_rate"], 0.5)
        self.assertAlmostEqual(metrics["macro_video_courage_rate"], 0.5)

    def test_runner_retries_truncated_provider_response(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary))
            llm = TruncateThenSucceedLLM(truncations=2)
            result = run_benchmark(
                run, llm_interface=llm, conditions=("text",), workers=1,
                retries=2,
            )
            self.assertEqual(result, {
                "completed": 3,
                "failed": 0,
                "requests": 3,
                "skipped": 0,
            })
            self.assertEqual(llm.calls, 5)
            rows = [
                read_json(path)
                for path in sorted((run / "results" / "qwen2.5-vl-7b" / "raw").glob("*.json"))
            ]
            self.assertEqual(sorted(row["attempts"] for row in rows), [1, 1, 3])
            self.assertTrue(all(set(row["attempt_max_tokens"]) == {64} for row in rows))

    @mock.patch.dict("os.environ", {"PROCESS_HALL_TRUNCATION_MAX_TOKENS": "1024"})
    def test_truncation_recovery_records_budgets_and_resumes(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary))
            llm = TruncateThenSucceedLLM(truncations=2)
            with mock.patch.object(llm, "query", wraps=llm.query) as query:
                result = run_benchmark(
                    run, llm_interface=llm, conditions=("text",), workers=1, retries=2,
                )
                self.assertEqual([c.kwargs["max_tokens"] for c in query.call_args_list],
                                 [64, 256, 1024, 64, 64])
            self.assertEqual(result["failed"], 0)
            paths = sorted((run / "results" / "qwen2.5-vl-7b" / "raw").glob("*.json"))
            before = {path: path.read_bytes() for path in paths}
            self.assertIn([64, 256, 1024], [read_json(p)["attempt_max_tokens"] for p in paths])
            resumed = run_benchmark(
                run, llm_interface=llm, conditions=("text",), workers=1, retries=2, resume=True,
            )
            self.assertEqual(resumed["skipped"], 3)
            self.assertEqual(llm.calls, 5)
            self.assertEqual(before, {path: path.read_bytes() for path in paths})

    def test_materialize_sorts_spans_chronologically(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = self.prepare(root, segments=1)
            question_path = run / "pilot_questions.jsonl"
            questions = read_jsonl(question_path)
            questions = [questions[0]]
            questions[0]["event_ids"] = ["later", "earlier"]
            questions[0]["reference_evidence_scope"] = ["later::event_span", "earlier::event_span"]
            questions[0]["reference_clip_spans"] = {"later": [5.0, 6.0], "earlier": [1.0, 2.0]}
            write_jsonl(question_path, questions)
            selection = read_jsonl(run / "pilot_manifest.jsonl")[:1]
            from egoproof.benchmark.common import question_hash
            selection[0]["question_content_hash"] = question_hash(questions[0])
            write_jsonl(run / "pilot_manifest.jsonl", selection)
            source = root / "source.mp4"
            source.write_bytes(b"source")
            encoded_spans = []

            def encode(_source, output, span, **_kwargs):
                encoded_spans.append(span)
                output.write_bytes(str(span).encode())

            def black(output, **_kwargs):
                output.write_bytes(b"black")

            def concat(parts, output, _ffmpeg):
                output.write_bytes(b"".join(path.read_bytes() for path in parts))

            with mock.patch("egoproof.benchmark.media.shutil.which", return_value="/bin/tool"), \
                 mock.patch("egoproof.benchmark.media._ffmpeg_version", return_value="ffmpeg test"), \
                 mock.patch("egoproof.benchmark.media._resolve_source", return_value=source), \
                 mock.patch("egoproof.benchmark.media._ffprobe", return_value={"duration": 10.0, "fps": 2.0, "frame_count": 20, "width": 640, "height": 448}), \
                 mock.patch("egoproof.benchmark.media._encode_span", side_effect=encode), \
                 mock.patch("egoproof.benchmark.media._black_clip", side_effect=black), \
                 mock.patch("egoproof.benchmark.media._concat", side_effect=concat):
                result = materialize_media(run)
                sidecar_path = next((run / "media").glob("*.json"))
                sidecar = read_json(sidecar_path)
                sidecar.pop("output_fps")
                sidecar.pop("output_frame_count")
                write_json(sidecar_path, sidecar)
                first_encoded_spans = list(encoded_spans)
                encoded_spans.clear()
                enriched = materialize_media(run)
            self.assertEqual(
                first_encoded_spans, [(1.0, 2.0), (5.0, 6.0)]
            )
            self.assertEqual(result["media_assets"], 1)
            self.assertEqual(encoded_spans, [])
            self.assertEqual(enriched["metadata_enriched"], 1)
            sidecar = read_json(sidecar_path)
            self.assertEqual(sidecar["output_fps"], 2.0)
            self.assertEqual(sidecar["output_frame_count"], 20)

    def test_materialize_deduplicates_assets_before_parallel_encoding(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shared_spans = {"event-0": [0.0, 1.0]}
            artifact = make_artifact(
                root,
                questions=[
                    make_question(0, template="template-a", spans=shared_spans),
                    make_question(1, template="template-b", spans=shared_spans),
                ],
                events=[make_event(0)],
            )
            run = self.prepare(
                root, artifact=artifact, segments=1, segment_pairs=1
            )
            source = root / "source.mp4"
            source.write_bytes(b"source")
            encoded_spans = []

            def encode(_source, output, span, **_kwargs):
                encoded_spans.append(span)
                output.write_bytes(b"clip")

            with mock.patch(
                "egoproof.benchmark.media.shutil.which", return_value="/bin/tool"
            ), mock.patch(
                "egoproof.benchmark.media._ffmpeg_version",
                return_value="ffmpeg test",
            ), mock.patch(
                "egoproof.benchmark.media._resolve_source", return_value=source
            ), mock.patch(
                "egoproof.benchmark.media._ffprobe",
                return_value={
                    "duration": 10.0, "fps": 2.0, "frame_count": 20,
                    "width": 640, "height": 448,
                },
            ) as probe, mock.patch(
                "egoproof.benchmark.media._encode_span", side_effect=encode
            ):
                result = materialize_media(run, workers=2)

            self.assertEqual(encoded_spans, [(0.0, 1.0)])
            self.assertEqual(result["cached_or_created"], 2)
            self.assertEqual(result["media_assets"], 1)
            self.assertEqual(result["created_assets"], 1)
            self.assertEqual(result["cached_assets"], 0)
            self.assertEqual(probe.call_count, 2)
            manifest_rows = read_jsonl(run / "media_manifest.jsonl")
            self.assertEqual(len(manifest_rows), 2)
            media_paths = {row["media_path"] for row in manifest_rows}
            self.assertEqual(len(media_paths), 1)
            for row in manifest_rows:
                self.assertTrue((run / row["media_path"]).is_file())
                self.assertTrue((run / row["sidecar_path"]).is_file())

    def test_media_pool_index_finds_flat_and_nested_complete_pairs(self):
        with tempfile.TemporaryDirectory() as temporary:
            pool = Path(temporary)
            (pool / "flat.mp4").write_bytes(b"flat")
            write_json(pool / "flat.json", {})
            nested = pool / "old-template" / "deeper"
            nested.mkdir(parents=True)
            (nested / "nested.mp4").write_bytes(b"nested")
            write_json(nested / "nested.json", {})
            write_json(pool / "orphan.json", {})

            index = _index_media_pool(pool)

            self.assertEqual(set(index), {"flat", "nested"})
            self.assertEqual(index["flat"], [
                (pool / "flat.mp4", pool / "flat.json")
            ])
            self.assertEqual(index["nested"], [
                (nested / "nested.mp4", nested / "nested.json")
            ])

    def test_materialize_reuses_nested_pool_asset_across_templates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shared_spans = {"event-0": [0.0, 1.0]}
            artifact = make_artifact(
                root,
                questions=[
                    make_question(0, template="new-template-a", spans=shared_spans),
                    make_question(1, template="new-template-b", spans=shared_spans),
                ],
                events=[make_event(0)],
            )
            run = self.prepare(
                root, artifact=artifact, segments=1, segment_pairs=1
            )
            source = root / "source.mp4"
            source.write_bytes(b"source")
            pool = root / "pool"
            self.add_pool_asset(pool / "renamed-old-template", source)

            result, encoded_spans = self.materialize_with_fake_tools(
                run, source, media_pool=pool
            )

            self.assertEqual(encoded_spans, [])
            self.assertEqual(result["pool_hits"], 1)
            self.assertEqual(result["media_assets"], 1)
            self.assertEqual(result["cached_assets"], 1)
            self.assertEqual(result["created_assets"], 0)
            rows = read_jsonl(run / "media_manifest.jsonl")
            self.assertEqual(len(rows), 2)
            self.assertEqual(len({row["media_path"] for row in rows}), 1)
            self.assertEqual(
                (run / rows[0]["media_path"]).read_bytes(), b"pooled-video"
            )

    def test_materialize_skips_invalid_pool_duplicates_and_uses_valid_one(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = make_artifact(
                root,
                questions=[make_question(0)],
                events=[make_event(0)],
            )
            run = self.prepare(root, artifact=artifact, segments=1)
            source = root / "source.mp4"
            source.write_bytes(b"source")
            pool = root / "pool"
            self.add_pool_asset(
                pool / "00-bad-media-hash", source,
                sidecar_updates={"media_hash": "wrong"},
            )
            self.add_pool_asset(
                pool / "01-bad-policy", source,
                sidecar_updates={"policy": {"fps": 99}},
            )
            self.add_pool_asset(
                pool / "02-bad-sha", source,
                sidecar_updates={"output_sha256": "wrong"},
            )
            self.add_pool_asset(
                pool / "03-valid", source, content=b"valid-pooled-video"
            )

            result, encoded_spans = self.materialize_with_fake_tools(
                run, source, media_pool=pool
            )

            self.assertEqual(encoded_spans, [])
            self.assertEqual(result["pool_hits"], 1)
            self.assertEqual(result["cached_assets"], 1)
            self.assertEqual(result["created_assets"], 0)
            output = next((run / "media").glob("*.mp4"))
            self.assertEqual(output.read_bytes(), b"valid-pooled-video")

    def test_materialize_encodes_when_all_pool_candidates_are_invalid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = make_artifact(
                root,
                questions=[make_question(0)],
                events=[make_event(0)],
            )
            run = self.prepare(root, artifact=artifact, segments=1)
            source = root / "source.mp4"
            source.write_bytes(b"source")
            pool = root / "pool"
            self.add_pool_asset(
                pool / "old-template", source,
                sidecar_updates={"output_sha256": "wrong"},
            )

            result, encoded_spans = self.materialize_with_fake_tools(
                run, source, media_pool=pool
            )

            self.assertEqual(encoded_spans, [(0.0, 1.0)])
            self.assertEqual(result["pool_hits"], 0)
            self.assertEqual(result["media_assets"], 1)
            self.assertEqual(result["cached_assets"], 0)
            self.assertEqual(result["created_assets"], 1)
            output = next((run / "media").glob("*.mp4"))
            self.assertEqual(output.read_bytes(), b"encoded-video")

    def test_materialize_rejects_nonpositive_workers(self):
        with self.assertRaisesRegex(ValueError, "invalid media rendering parameters"):
            materialize_media("run", workers=0)

    def test_sampling_policy_changes_only_video_request_hashes(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary))
            self.add_fake_media(run)
            run_benchmark(
                run, llm_interface=FakeLLM(), conditions=("video", "text"),
                workers=1, video_max_frames=768,
            )
            first = {
                (row["question_id"], row["condition"]): row["request_hash"]
                for row in read_jsonl(run / "requests" / "qwen2.5-vl-7b.jsonl")
            }
            run_benchmark(
                run, llm_interface=FakeLLM(), conditions=("video", "text"),
                workers=1, video_max_frames=384,
            )
            second = {
                (row["question_id"], row["condition"]): row["request_hash"]
                for row in read_jsonl(run / "requests" / "qwen2.5-vl-7b.jsonl")
            }
            for key in first:
                if key[1] == "video":
                    self.assertNotEqual(first[key], second[key])
                else:
                    self.assertEqual(first[key], second[key])

    def test_sampling_audit_uses_all_short_video_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sidecar = root / "clip.json"
            write_json(sidecar, {
                "output_duration_sec": 12.0,
                "output_fps": 2.0,
                "output_frame_count": 24,
            })
            audit = _media_sampling_audit(
                root, {"sidecar_path": "clip.json"},
                sampling_fps=2.0, max_frames=768,
            )
            self.assertEqual(audit["sampled_frame_count"], 24)
            self.assertEqual(audit["sampled_frame_indices"], list(range(24)))
            self.assertEqual(audit["sampled_timestamps_sec"][0], 0.0)
            self.assertEqual(audit["sampled_timestamps_sec"][-1], 11.5)

    def test_sampling_audit_caps_long_video_at_768_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sidecar = root / "clip.json"
            write_json(sidecar, {
                "output_duration_sec": 450.0,
                "output_fps": 2.0,
                "output_frame_count": 900,
            })
            audit = _media_sampling_audit(
                root, {"sidecar_path": "clip.json"},
                sampling_fps=2.0, max_frames=768,
            )
            self.assertEqual(audit["sampled_frame_count"], 768)
            self.assertEqual(audit["sampled_frame_indices"][0], 0)
            self.assertEqual(audit["sampled_frame_indices"][-1], 899)
            self.assertEqual(audit["sampled_timestamps_sec"][0], 0.0)
            self.assertEqual(audit["sampled_timestamps_sec"][-1], 449.5)

    def test_publish_rendered_uses_destination_filesystem_for_atomic_replace(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / "scratch-like-work"
            destination = root / "project-like-output"
            work.mkdir()
            destination.mkdir()
            rendered = work / "rendered.mp4"
            rendered.write_bytes(b"rendered-video")
            output = destination / "media.mp4"
            original_replace = Path.replace
            replace_sources = []

            def checked_replace(source, target):
                replace_sources.append(Path(source))
                self.assertEqual(Path(source).parent, Path(target).parent)
                return original_replace(source, target)

            with mock.patch.object(Path, "replace", new=checked_replace):
                _publish_rendered(rendered, output)

            self.assertEqual(output.read_bytes(), b"rendered-video")
            self.assertEqual(len(replace_sources), 1)
            self.assertEqual(list(destination.glob(".*.tmp")), [])


class ProcedurePriorTest(unittest.TestCase):
    """The documented-order prior split reported by `benchmark score`."""

    def _events(self, indices):
        events = []
        for position, instruction_index in enumerate(indices):
            event = make_event(position)
            event.instruction = {
                "index": instruction_index,
                "membership": "unscheduled" if instruction_index < 0 else "aligned",
                "text": None if instruction_index < 0 else f"step {instruction_index}",
            }
            events.append(event)
        return {event.event_id: event for event in events}

    def _question(self, event_ids):
        question = make_question(0)
        question.event_ids = list(event_ids)
        return question

    def test_ascending_documented_indices_match_the_prior(self):
        index = self._events([0, 1, 2])
        self.assertIs(
            _procedure_prior_match(self._question(index), index), True
        )

    def test_out_of_order_window_is_prior_free(self):
        index = self._events([2, 0, 1])
        self.assertIs(
            _procedure_prior_match(self._question(index), index), False
        )

    def test_repeated_step_is_prior_free(self):
        # "A, B, A" is not the written procedure read back, even though its
        # indices never decrease as a multiset.
        index = self._events([0, 1, 0])
        self.assertIs(
            _procedure_prior_match(self._question(index), index), False
        )

    def test_unscheduled_segment_is_prior_free(self):
        # The procedure gives no position to an unscheduled action, so the
        # prior cannot answer these at all.
        index = self._events([0, -1, 1])
        self.assertIs(
            _procedure_prior_match(self._question(index), index), False
        )

    def test_order_follows_observation_not_event_id(self):
        index = self._events([0, 1, 2])
        events = list(index.values())
        # Observed last, documented first: reading the events in id order would
        # call this a prior match.
        events[0].event["start_sec"] = 99.0
        events[0].event["end_sec"] = 100.0
        self.assertIs(
            _procedure_prior_match(self._question(index), index), False
        )

    def test_single_event_question_has_no_prior(self):
        index = self._events([0])
        self.assertIsNone(_procedure_prior_match(self._question(index), index))

    def _row(self, question_id, *, match, correct, condition="video"):
        return {
            "condition": condition,
            "is_correct": correct,
            "procedure_prior_match": match,
            "question_id": question_id,
            "template_id": "egooops_e_window_order_v1",
        }

    def test_metrics_split_the_two_subsets(self):
        rows = [
            self._row("q0", match=True, correct=True),
            self._row("q1", match=True, correct=True),
            self._row("q2", match=False, correct=True),
            self._row("q3", match=False, correct=False),
            self._row("q4", match=None, correct=True),
        ]
        metrics = scoring._procedure_prior_metrics(rows)
        template = metrics["templates"]["egooops_e_window_order_v1"]
        self.assertEqual(metrics["total"], 4)
        self.assertEqual(template["prior_match"]["accuracy"], 1.0)
        self.assertEqual(template["prior_free"]["accuracy"], 0.5)
        self.assertEqual(template["prior_gap"], 0.5)

    def test_metrics_leave_the_gap_open_when_a_subset_is_empty(self):
        metrics = scoring._procedure_prior_metrics([
            self._row("q0", match=True, correct=True),
        ])
        template = metrics["templates"]["egooops_e_window_order_v1"]
        self.assertIsNone(template["prior_free"])
        self.assertIsNone(template["prior_gap"])

    def test_report_section_renders_both_subsets(self):
        rows = [
            self._row("q0", match=True, correct=True),
            self._row("q1", match=False, correct=False),
        ]
        section = "\n".join(scoring._procedure_prior_report_section({
            "conditions": {"video": scoring._procedure_prior_metrics(rows)},
            "overall": scoring._procedure_prior_metrics(rows),
        }))
        self.assertIn("## Documented-order prior", section)
        self.assertIn("| video | egooops_e_window_order_v1 | 1 | 1.0000 | 1 | 0.0000 | +1.0000 |", section)

    def test_report_section_without_ordering_questions(self):
        section = "\n".join(scoring._procedure_prior_report_section({
            "conditions": {"video": scoring._procedure_prior_metrics([])},
            "overall": scoring._procedure_prior_metrics([]),
        }))
        self.assertIn("No ordering questions in this run.", section)


if __name__ == "__main__":
    unittest.main()
