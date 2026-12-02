import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout

from egoproof.cli import main as cli_main
from egoproof.gates import run_admission_gates, run_preflight
from egoproof.io import content_hash, read_json, read_jsonl, write_json, write_jsonl
from egoproof.models import EventRecord, QuestionRecord
from egoproof.validation import validate_artifact_dir
from egoproof.workflow import convert_dataset, generate_from_events


OFFICIAL_MISTAKE_CLASSES = [
    "working with wrong objects",
    "grasping wrong objects and releasing them without using",
    "correction of mistake actions",
    "unintended actions",
    "working in the wrong way or moving",
    "others",
]


class PreflightAndAdmissionGateTest(unittest.TestCase):
    def make_artifact(self, root: Path) -> Path:
        source = root / "dataset"
        meta = source / "EgoOops-annotations" / "meta"
        meta.mkdir(parents=True)
        metadata = {
            "videos": [{
                "task_id": "ion",
                "video_id": "V001",
                "segments": [
                    {
                        "startTime": 0.0,
                        "endTime": 2.0,
                        "instruction": 0,
                        "labels": [3],
                        "caption": "unintended action",
                    },
                    {
                        "startTime": 2.5,
                        "endTime": 5.5,
                        "instruction": 1,
                        "labels": [],
                        "caption": "",
                    },
                    # The unscheduled segment sits between the second and the
                    # third step so that one pair of named steps is three
                    # segment positions apart, which is what
                    # egooops_e_observed_order_v1 now requires.
                    {
                        "startTime": 6.0,
                        "endTime": 10.0,
                        "instruction": -1,
                        "labels": [3],
                        "caption": "unplanned unintended action",
                    },
                    {
                        "startTime": 10.5,
                        "endTime": 12.0,
                        "instruction": 2,
                        "labels": [],
                        "caption": "",
                    },
                ],
            }],
            "instructions": {
                "ion": ["First step.", "Second step.", "Third step."]
            },
        }
        (meta / "metadata.json").write_text(
            json.dumps(metadata), encoding="utf-8"
        )
        (meta / "mistake_classes.json").write_text(
            json.dumps(OFFICIAL_MISTAKE_CLASSES), encoding="utf-8"
        )
        out = root / "artifact"
        convert_dataset("egooops", source, "dev", out)
        audit_path = out / "converter_audit_report.json"
        audit = read_json(audit_path)
        audit["checks"]["media_duration"] = {
            "status": "pass",
            "measured": {
                "V001": {
                    "media_duration": 12.5,
                    "max_annotated_end": 12.0,
                    "overrun": -0.5,
                }
            },
        }
        write_json(audit_path, audit)
        generate_from_events(
            out / "events.jsonl", out / "candidate_questions.jsonl"
        )
        return out

    @staticmethod
    def content_without_gate(questions):
        values = []
        for question in questions:
            value = question.to_dict()
            value.pop("gate_record")
            values.append(value)
        return content_hash(values)

    def test_preflight_passes_all_emitting_templates_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            before = read_jsonl(out / "candidate_questions.jsonl", QuestionRecord)
            before_hash = self.content_without_gate(before)

            report = run_preflight(out)
            after = read_jsonl(out / "candidate_questions.jsonl", QuestionRecord)
            self.assertEqual(report["counts"]["fail"], 0)
            self.assertEqual(report["counts"]["pending"], 0)
            self.assertEqual(set(report["template_counts"]), {
                "egooops_e_step_existence_v1",
                "egooops_s_mistake_detection_v1",
                "egooops_c0_membership_v1",
                "egooops_e_observed_order_v1",
                "egooops_e_window_order_v1",
                "egooops_c1_window_order_consistency_v1",
            })
            self.assertTrue(all(
                question.gate_record["semantic_validity"] == "pending"
                for question in after
            ))
            events = read_jsonl(out / "events.jsonl", EventRecord)
            unscheduled = next(
                event for event in events
                if event.instruction["membership"] == "unscheduled"
            )
            unscheduled_status = next(
                question for question in after
                if question.template_id == "egooops_s_mistake_detection_v1"
                and question.event_ids == [unscheduled.event_id]
            )
            self.assertEqual(unscheduled_status.gold_answer, "mistake made")
            unscheduled_existence = next(
                question for question in after
                if question.template_id == "egooops_e_step_existence_v1"
                and question.event_ids == [unscheduled.event_id]
            )
            self.assertEqual(
                unscheduled_existence.gold_answer,
                "another visible action not listed above",
            )
            self.assertEqual(
                unscheduled_status.upstream_question_ids,
                [unscheduled_existence.question_id],
            )
            self.assertEqual(before_hash, self.content_without_gate(after))
            self.assertFalse((out / "questions.jsonl").exists())
            self.assertTrue(validate_artifact_dir(out, write_report=False)["schema_valid"])

            tracked = [
                out / "candidate_questions.jsonl",
                out / "preflight_records.jsonl",
                out / "preflight_report.json",
                out / "dataset_manifest.json",
            ]
            hashes = [content_hash(path.read_text(encoding="utf-8")) for path in tracked]
            run_preflight(out)
            self.assertEqual(
                hashes,
                [content_hash(path.read_text(encoding="utf-8")) for path in tracked],
            )

    def test_all_emitting_templates_receive_minimal_canonical_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            prompt_context = read_json(out / "prompt_context.json")
            questions = read_jsonl(out / "candidate_questions.jsonl", QuestionRecord)
            by_template = {}
            for question in questions:
                by_template.setdefault(question.template_id, question)

            expected_templates = {
                "egooops_e_step_existence_v1",
                "egooops_s_mistake_detection_v1",
                "egooops_c0_membership_v1",
                "egooops_e_observed_order_v1",
                "egooops_e_window_order_v1",
                "egooops_c1_window_order_consistency_v1",
            }
            self.assertEqual(set(by_template), expected_templates)
            self.assertEqual(
                [step["text"] for step in prompt_context["procedures"]["ion"]],
                ["First step.", "Second step.", "Third step."],
            )
            self.assertEqual(
                [item["label"] for item in prompt_context["mistake_taxonomy"]],
                OFFICIAL_MISTAKE_CLASSES,
            )
            self.assertEqual(
                prompt_context["sources"]["procedures"]["provenance"], "official"
            )
            self.assertEqual(
                prompt_context["sources"]["mistake_class_definitions"]["provenance"],
                "audited_interpretation",
            )

            for template_id, question in by_template.items():
                with self.subTest(template=template_id):
                    spec = question.authoritative_spec
                    self.assertTrue(spec["required"])
                    self.assertEqual(
                        spec["prompt_context_hash"], prompt_context["content_hash"]
                    )
                    self.assertNotIn("unplanned unintended action", spec["text"])

            existence = by_template["egooops_e_step_existence_v1"].authoritative_spec["text"]
            self.assertIn("Predefined procedure for task ion", existence)
            self.assertIn('select "cannot determine"', existence)
            self.assertIn(
                'select "another visible action not listed above"', existence
            )

            correctness = by_template["egooops_s_mistake_detection_v1"].authoritative_spec["text"]
            self.assertIn("Unintended-action definition:", correctness)
            self.assertIn("does not by itself determine whether it is a mistake", correctness)

            membership = by_template["egooops_c0_membership_v1"].authoritative_spec["text"]
            self.assertIn("Predefined procedure for task ion", membership)
            self.assertIn("belongs to a predefined step only when", membership)

            taxonomy_id = "egooops_c3_fulfilment_taxonomy_v1"
            if taxonomy_id in by_template:
                taxonomy = by_template[taxonomy_id].authoritative_spec["text"]
                self.assertIn("Deviation categories for this probe:", taxonomy)
                self.assertIn('select "cannot determine"', taxonomy.casefold())

            observed = by_template["egooops_e_observed_order_v1"].authoritative_spec["text"]
            self.assertIn("ends no later than", observed)
            self.assertNotIn("documented procedure", observed.casefold())

            sequence = by_template["egooops_e_window_order_v1"].authoritative_spec["text"]
            self.assertIn("one continuous, unedited excerpt", sequence)
            self.assertIn("not the order a procedure would prescribe", sequence)
            # Red line: two thirds of the gold sequences are the documented
            # order, so the procedure must never reach this prompt.
            self.assertNotIn("Documented procedure", sequence)
            self.assertNotIn("Predefined procedure", sequence)

    def test_prompt_context_hash_tampering_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            context_path = out / "prompt_context.json"
            context = read_json(context_path)
            context["procedures"]["ion"][0]["text"] = "Tampered step."
            write_json(context_path, context)
            with self.assertRaisesRegex(ValueError, "content hash mismatch"):
                run_preflight(out)

    def test_preflight_accepts_template_equivalent_option_permutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            rows = read_jsonl(out / "candidate_questions.jsonl")
            rows[0]["options"].reverse()
            write_jsonl(out / "candidate_questions.jsonl", rows)

            report = run_preflight(out)
            self.assertEqual(report["counts"]["fail"], 0)
            self.assertEqual(report["counts"]["pending"], 0)

    def test_preflight_rejects_cross_task_existence_distractor(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            rows = read_jsonl(out / "candidate_questions.jsonl")
            target = next(
                row for row in rows
                if row["template_id"] == "egooops_e_step_existence_v1"
            )
            replace_index = next(
                index for index, option in enumerate(target["options"])
                if option not in {
                    target["gold_answer"],
                    "cannot determine",
                    "another visible action not listed above",
                }
            )
            target["options"][replace_index] = "Foreign-task distractor."
            write_jsonl(out / "candidate_questions.jsonl", rows)

            report = run_preflight(out)
            self.assertGreater(report["counts"]["fail"], 0)
            self.assertIn(
                "step_existence_requires_same_task_options",
                report["reason_code_counts"],
            )

    def test_cli_runs_preflight_and_acde_but_rejects_bf(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            with redirect_stdout(io.StringIO()):
                code = cli_main([
                    "preflight", "--artifact-dir", str(out),
                ])
            self.assertEqual(code, 0)
            self.assertTrue((out / "preflight_records.jsonl").is_file())

            with redirect_stdout(io.StringIO()):
                code = cli_main([
                    "gate", "--artifact-dir", str(out), "--gates", "A,C,D,E",
                ])
            self.assertEqual(code, 0)
            self.assertTrue((out / "gate_records.jsonl").is_file())
            questions = read_jsonl(out / "candidate_questions.jsonl", QuestionRecord)
            self.assertTrue(all(
                item.gate_record["semantic_validity"] == "pass"
                and item.gate_record["distractor_quality"] == "pass"
                and item.gate_record["structural_leakage"] == "pass"
                and item.gate_record["exact_input_decidability"] == "pending"
                and item.gate_record["human_validation"] == "pending"
                for item in questions
            ))

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                code = cli_main([
                    "gate", "--artifact-dir", str(out), "--gates", "B",
                ])
            self.assertEqual(code, 1)
            self.assertIn("remain pending", stderr.getvalue())

    def test_preflight_reports_deterministic_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            rows = read_jsonl(out / "candidate_questions.jsonl")
            rows[0]["gold_answer"] = next(
                option for option in rows[0]["options"]
                if option != rows[0]["gold_answer"]
            )
            rows[1]["options"][1] = rows[1]["options"][0]
            rows[2]["reference_evidence_scope"] = ["missing_evidence"]
            event_id = rows[3]["event_ids"][0]
            events = {
                event["event_id"]: event
                for event in read_jsonl(out / "events.jsonl")
            }
            rows[3]["reference_clip_spans"][event_id][0] = (
                events[event_id]["event"]["start_sec"] + 0.1
            )
            rows[4]["authoritative_spec"] = {
                "required": True,
                "source_id": None,
                "text": None,
            }
            rows[5]["question"] += " altered"
            rows[6]["options"].append("extra option")
            rows[7]["options"] = [rows[7]["gold_answer"]]
            write_jsonl(out / "candidate_questions.jsonl", rows)

            report = run_preflight(out)
            records = read_jsonl(out / "preflight_records.jsonl")
            reasons = {
                reason
                for record in records
                for reason in record["reason_codes"]
            }
            self.assertGreaterEqual(report["counts"]["fail"], 8)
            self.assertIn("gold_answer_mismatch", reasons)
            self.assertIn("duplicate_options", reasons)
            self.assertIn("evidence_scope_mismatch", reasons)
            self.assertIn("clip_does_not_cover_event", reasons)
            self.assertIn("required_authoritative_spec_incomplete", reasons)
            self.assertIn("question_mismatch", reasons)
            self.assertIn("options_mismatch", reasons)

    def test_preflight_keeps_questions_pending_without_media_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            audit_path = out / "converter_audit_report.json"
            audit = read_json(audit_path)
            audit["checks"]["media_duration"] = {
                "status": "not_checked",
                "reason": "test fixture",
            }
            write_json(audit_path, audit)
            report = run_preflight(out)
            self.assertEqual(report["counts"]["pending"], report["counts"]["total"])
            self.assertEqual(report["counts"]["fail"], 0)
            self.assertEqual(
                report["reason_code_counts"],
                {"media_duration_unavailable": report["counts"]["total"]},
            )

    def test_validator_rejects_gate_sidecar_mismatch_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            run_preflight(out)
            records = read_jsonl(out / "preflight_records.jsonl")
            broken = copy.deepcopy(records)
            broken[0]["status"] = "fail"
            write_jsonl(out / "preflight_records.jsonl", broken)
            report = validate_artifact_dir(out, write_report=False)
            self.assertFalse(report["schema_valid"])
            self.assertTrue(any(
                "aggregate status mismatch" in error for error in report["errors"]
            ))

            write_jsonl(
                out / "preflight_records.jsonl", records + [copy.deepcopy(records[0])]
            )
            report = validate_artifact_dir(out, write_report=False)
            self.assertFalse(report["schema_valid"])
            self.assertIn("duplicate gate record question_id", report["errors"])

            dangling = copy.deepcopy(records)
            dangling[0]["question_id"] = "missing_question"
            write_jsonl(out / "preflight_records.jsonl", dangling)
            report = validate_artifact_dir(out, write_report=False)
            self.assertFalse(report["schema_valid"])
            self.assertTrue(any(
                "dangling question_id" in error for error in report["errors"]
            ))

            write_jsonl(out / "preflight_records.jsonl", records)
            (out / "preflight_records.jsonl").unlink()
            report = validate_artifact_dir(out, write_report=False)
            self.assertFalse(report["schema_valid"])
            self.assertIn(
                "manifest preflight records output is missing", report["errors"]
            )

    def test_missing_policy_stays_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            definitions = read_json(out / "question_templates.json")
            target = definitions[0]["template_id"]
            definitions[0]["admission_policy"] = {}
            write_json(out / "question_templates.json", definitions)
            run_admission_gates(out, ["A"])
            questions = read_jsonl(out / "candidate_questions.jsonl", QuestionRecord)
            target_questions = [item for item in questions if item.template_id == target]
            self.assertTrue(target_questions)
            self.assertTrue(all(
                item.gate_record["semantic_validity"] == "pending"
                for item in target_questions
            ))

    def test_gate_d_detects_authoritative_spec_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            rows = read_jsonl(out / "candidate_questions.jsonl")
            target = next(
                row for row in rows
                if row["template_id"] == "egooops_c0_membership_v1"
            )
            target["authoritative_spec"]["text"] = (
                f'The answer is {target["gold_answer"]}.'
            )
            write_jsonl(out / "candidate_questions.jsonl", rows)
            report = run_admission_gates(out, ["D"])
            self.assertIn(
                "authoritative_spec_reveals_gold",
                report["reason_code_counts"],
            )
            questions = read_jsonl(out / "candidate_questions.jsonl", QuestionRecord)
            actual = next(item for item in questions if item.question_id == target["question_id"])
            self.assertEqual(actual.gate_record["structural_leakage"], "fail")

    def test_gate_d_rejects_target_caption_but_accepts_full_taxonomy(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            baseline = run_admission_gates(out, ["D"])
            self.assertNotIn(
                "authoritative_spec_contains_source_caption",
                baseline["reason_code_counts"],
            )

            rows = read_jsonl(out / "candidate_questions.jsonl")
            events = {
                event["event_id"]: event
                for event in read_jsonl(out / "events.jsonl")
            }
            target, caption = next(
                (row, events[event_id]["mistake"]["description"])
                for row in rows
                for event_id in row["event_ids"]
                if events[event_id]["mistake"].get("description")
            )
            target["authoritative_spec"]["text"] += f"\nTarget note: {caption}"
            write_jsonl(out / "candidate_questions.jsonl", rows)
            report = run_admission_gates(out, ["D"])
            self.assertIn(
                "authoritative_spec_contains_source_caption",
                report["reason_code_counts"],
            )

    def test_gate_e_detects_option_position_imbalance(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_artifact(Path(tmp))
            rows = read_jsonl(out / "candidate_questions.jsonl")
            for row in rows:
                if row["template_id"] == "egooops_e_step_existence_v1":
                    gold = row["gold_answer"]
                    row["options"] = [gold] + [
                        option for option in row["options"] if option != gold
                    ]
            write_jsonl(out / "candidate_questions.jsonl", rows)
            report = run_admission_gates(out, ["E"])
            self.assertIn("option_position_imbalance", report["reason_code_counts"])
            questions = read_jsonl(out / "candidate_questions.jsonl", QuestionRecord)
            self.assertTrue(all(
                item.gate_record["balance_duplication"] == "fail"
                for item in questions
                if item.template_id == "egooops_e_step_existence_v1"
            ))
