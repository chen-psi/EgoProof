import json
import tempfile
import unittest
from pathlib import Path

from egoproof.adapters import get_adapter
from egoproof.adapters.egooops.prompt_context import MISTAKE_CLASSES
from egoproof.io import read_json, read_jsonl, write_json, write_jsonl
from egoproof.migration import migrate_artifact
from egoproof.models import QuestionRecord
from egoproof.validation import validate_artifact_dir
from egoproof.workflow import build_dataset

class EgoProofMigrationTest(unittest.TestCase):
    def make_legacy_artifact(self, root: Path) -> Path:
        source = root / "dataset"
        meta = source / "EgoOops-annotations" / "meta"
        meta.mkdir(parents=True)
        (meta / "metadata.json").write_text(json.dumps({
            "videos": [{
                "task_id": "ion",
                "video_id": "V001",
                "segments": [
                    {"startTime": 0.0, "endTime": 2.0, "instruction": 0, "labels": [], "caption": ""},
                    {"startTime": 2.5, "endTime": 4.5, "instruction": 1, "labels": [], "caption": ""},
                    {"startTime": 5.0, "endTime": 6.0, "instruction": 2, "labels": [], "caption": ""},
                    {"startTime": 6.5, "endTime": 7.5, "instruction": -1, "labels": [3], "caption": "unintended"},
                ],
            }],
            "instructions": {
                "ion": ["First step.", "Second step.", "Third step."]
            },
        }), encoding="utf-8")
        (meta / "mistake_classes.json").write_text(json.dumps([
            *MISTAKE_CLASSES,
        ]), encoding="utf-8")
        artifact = root / "legacy"
        build_dataset("egooops", source, "dev", artifact, seed=7)
        for name in ("events.jsonl", "candidate_questions.jsonl"):
            rows = read_jsonl(artifact / name)
            for row in rows:
                row["schema_version"] = "4.5"
                if name == "candidate_questions.jsonl":
                    row["gate_record"] = {
                        "decidability": "pass",
                        "blind_filter": "pending",
                        "distractor_quality": "not_applicable",
                        "axis_purity": "pending",
                        "balance": "pending",
                        "human_validation": "pending",
                    }
            write_jsonl(artifact / name, rows)
        for name in ("question_templates.json", "dependency_templates.json"):
            values = read_json(artifact / name)
            for value in values:
                value["schema_version"] = "4.5"
                value.pop("admission_policy", None)
            write_json(artifact / name, values)
        questions = read_jsonl(artifact / "candidate_questions.jsonl")
        source_question = next(
            value for value in questions
            if value["template_id"] == "egooops_e_step_existence_v1"
        )
        contradiction_id = "egooops_legacy_contradiction"
        source_question["downstream_question_ids"] = sorted(
            source_question["downstream_question_ids"] + [contradiction_id]
        )
        contradiction = {
            **source_question,
            "diagnostic_chain": False,
            "downstream_question_ids": [],
            "family": "contradiction",
            "gold_answer": "no",
            "main_score": True,
            "options": ["yes", "no", "cannot determine"],
            "question": "By the end of this clip, was the step completed correctly?",
            "question_id": contradiction_id,
            "template_id": "egooops_s_contradiction_v1",
            "upstream_question_ids": [source_question["question_id"]],
        }
        questions.append(contradiction)
        write_jsonl(artifact / "candidate_questions.jsonl", questions)

        templates = read_json(artifact / "question_templates.json")
        templates.append({
            "answerability": "answerable",
            "authoritative_spec": {"required": False, "source_id": None, "text": None},
            "blocked_reason": None,
            "chain_layer": "State/Outcome",
            "chain_position": 3,
            "dataset": "egooops",
            "dependency_template_id": "egooops_dependency_manifest_v1",
            "diagnostic_chain": False,
            "distractor_required": False,
            "false_answer_template": "yes",
            "false_claim_template": "The worker completed this step correctly.",
            "family": "contradiction",
            "gold_answer_template": "no",
            "implementation": "state_contradiction",
            "main_score": True,
            "option_templates": ["yes", "no", "cannot determine"],
            "perturbed_slot": "completion_correctness",
            "question_template": "By the end of this clip, was the step completed correctly?",
            "schema_version": "4.5",
            "status": "active",
            "template_id": "egooops_s_contradiction_v1",
        })
        write_json(artifact / "question_templates.json", templates)

        dependencies = read_json(artifact / "dependency_templates.json")
        dependencies[0]["question_template_edges"].append({
            "basis": "Legacy contradiction edge.",
            "materialization": "question_record",
            "source_template_id": "egooops_e_step_existence_v1",
            "target_template_id": "egooops_s_contradiction_v1",
            "type": "required",
        })
        write_json(artifact / "dependency_templates.json", dependencies)

        omissions = read_jsonl(artifact / "generation_omissions.jsonl")
        omissions.append({
            "event_ids": list(source_question["event_ids"]),
            "reason": "annotation_exceeds_media_duration",
            "template_id": "egooops_s_contradiction_v1",
            "video_id": source_question["video_id"],
        })
        write_jsonl(artifact / "generation_omissions.jsonl", omissions)
        manifest = read_json(artifact / "dataset_manifest.json")
        manifest["schema_version"] = "4.5"
        manifest["benchmark_version"] = "1.4"
        manifest["capabilities"]["schema_version"] = "4.5"
        manifest["versioning"]["shared_schema_version"] = "4.5"
        manifest["capabilities"]["qa_families"].append("contradiction")
        for key in ("governance", "active_portfolio", "headline_eligible"):
            manifest.pop(key, None)
        write_json(artifact / "dataset_manifest.json", manifest)
        write_jsonl(artifact / "gate_records.jsonl", [{"legacy": True}])
        write_json(artifact / "gate_report.json", {"legacy": True})
        return artifact

    def test_explicit_migration_preserves_source_and_resets_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = self.make_legacy_artifact(root)
            before = {
                path.name: path.read_bytes()
                for path in legacy.iterdir() if path.is_file()
            }
            target = root / "migrated"
            report = migrate_artifact(
                legacy, target, benchmark_version="1.5"
            )

            self.assertEqual(before, {
                path.name: path.read_bytes()
                for path in legacy.iterdir() if path.is_file()
            })
            self.assertEqual(report["source_schema_version"], "4.5")
            self.assertEqual(report["target_schema_version"], "5.0")
            self.assertEqual(report["migration_policy_version"], "process_hall_4_5_to_4_9_v3")
            self.assertEqual(report["removed_templates"], [{
                "candidate_questions_removed": 1,
                "generation_omissions_removed": 1,
                "reason": "superseded_by_future_matched_targeted_misleading",
                "replacement_template_id": "egooops_s_mistake_detection_v1",
                "template_id": "egooops_s_contradiction_v1",
            }])
            self.assertIn("gate_records.jsonl", report["excluded_legacy_gate_outputs"])
            self.assertFalse((target / "gate_records.jsonl").exists())
            questions = read_jsonl(target / "candidate_questions.jsonl", QuestionRecord)
            self.assertFalse(any(
                item.template_id == "egooops_s_contradiction_v1" for item in questions
            ))
            self.assertFalse(any(
                "egooops_legacy_contradiction" in (
                    item.upstream_question_ids + item.downstream_question_ids
                ) for item in questions
            ))
            self.assertTrue(all(
                set(item.gate_record.values()) == {"pending"} for item in questions
            ))
            manifest = read_json(target / "dataset_manifest.json")
            self.assertEqual(manifest["schema_version"], "5.0")
            self.assertEqual(manifest["governance"], "collaborator_owned_external")
            self.assertFalse(manifest["officially_admitted"])
            self.assertNotIn("contradiction", manifest["capabilities"]["qa_families"])
            self.assertEqual(manifest["counts"]["question_templates"], 12)
            self.assertFalse(any(
                value["template_id"] == "egooops_s_contradiction_v1"
                for value in read_json(target / "question_templates.json")
            ))
            # Both manifests are rebuilt from the adapter rather than patched,
            # so the migrated artifact carries the current dependency taxonomy.
            adapter = get_adapter("egooops")
            self.assertEqual(
                read_json(target / "dependency_templates.json"),
                [item.to_dict() for item in adapter.dependency_templates()],
            )
            self.assertEqual(
                read_json(target / "question_templates.json"),
                [
                    template.definition.to_dict()
                    for template in adapter.question_templates()
                ],
            )
            # Demoted relations do not survive as item links either.
            for item in questions:
                if item.template_id in {
                    "egooops_e_duration_value_v1",
                    "egooops_e_duration_compare_v1",
                    "egooops_c3_fulfilment_taxonomy_v1",
                }:
                    with self.subTest(question=item.question_id):
                        self.assertEqual(item.upstream_question_ids, [])
                        self.assertEqual(item.downstream_question_ids, [])
            self.assertFalse(any(
                value["template_id"] == "egooops_s_contradiction_v1"
                for value in read_jsonl(target / "generation_omissions.jsonl")
            ))
            self.assertEqual(manifest["counts"]["candidate_questions"], len(questions))
            self.assertEqual(
                manifest["counts"]["generation_omissions"],
                len(read_jsonl(target / "generation_omissions.jsonl")),
            )
            self.assertTrue(
                validate_artifact_dir(target, write_report=False)["schema_valid"]
            )

    def test_migration_refuses_existing_or_in_place_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = self.make_legacy_artifact(root)
            with self.assertRaisesRegex(ValueError, "different output"):
                migrate_artifact(legacy, legacy, benchmark_version="1.5")
            existing = root / "existing"
            existing.mkdir()
            with self.assertRaisesRegex(ValueError, "already exists"):
                migrate_artifact(legacy, existing, benchmark_version="1.5")


if __name__ == "__main__":
    unittest.main()
