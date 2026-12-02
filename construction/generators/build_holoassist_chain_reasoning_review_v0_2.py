#!/usr/bin/env python3
"""Build the HoloAssist 10-chain pre-gold reasoning review package v0.2."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from build_holoassist_design_feedback_review import (
    audio_count,
    canonical_json,
    locate_ffmpeg,
    only_video_stream,
    output_probe_fields,
    parse_checksums,
    probe,
    read_json,
    read_jsonl,
    render_clip,
    sha256_bytes,
    sha256_file,
    write_checksums,
    write_json,
    write_jsonl,
)


PACKAGE_NAME = "HoloAssist_10_Chain_Reasoning_Review_20260727_v0_2"
CAMPAIGN_ID = "holoassist_10_chain_reasoning_review_20260727_v0_2"
PACKAGE_SCHEMA = "process_hall.multidataset.holoassist_chain_review_package.v0.2"
CATALOG_SCHEMA = "process_hall.multidataset.holoassist_chain_review_catalog.v0.2"
MEDIA_SCHEMA = "process_hall.multidataset.holoassist_rendered_exact_input.v0.2"
SELECTED_CHAIN_NUMBERS = (1, 4, 5, 9, 11, 23, 28, 35, 64, 68)
FPS = 30
BASE_TEMPLATE_FILES = {
    "LICENSE-CDLA-PERMISSIVE-2.0.txt",
    "app.js",
    "index.html",
    "run_review.bat",
    "run_review.sh",
    "serve.py",
    "styles.css",
    "validate_submission.py",
    "verify_package.py",
}
CUSTOM_TEMPLATE_FILES = {
    "app.js",
    "index.html",
    "validate_submission.py",
    "verify_package.py",
}
FORBIDDEN_KEYS = {
    "action_correctness",
    "answer_id",
    "candidate_answer",
    "candidate_answer_basis",
    "candidate_answer_is_gold",
    "candidate_semantic_option_id",
    "correct_answer",
    "correct_option_id",
    "corrected_by",
    "gold",
    "gold_answer",
    "incorrect_action_explanation",
    "organizer_reference",
    "organizer_source",
    "source_action_event",
    "source_answer",
    "source_answer_id",
    "source_correction_event",
    "source_media",
    "source_media_relpath",
    "source_proposal",
}


def options(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"option_id": key, "text": text} for key, text in pairs]


CORRECTION_LINKED_EVENT_SPECS: dict[int, dict[str, Any]] = {
    1: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            ("unscrew_fastener", "unscrewing the hex-socket-head fastener"),
            ("rotate_nightstand", "rotating the nightstand"),
            (
                "contact_no_turn",
                "approaching or touching the fastener without a visible turn",
            ),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
    4: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            ("release_wheel", "releasing or dropping the wheel"),
            ("screw_wheel", "screwing the wheel"),
            ("unscrew_wheel", "unscrewing the wheel"),
            ("hold_wheel", "holding the wheel without releasing or turning it"),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
    5: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            (
                "pull_attached_lens",
                "pulling or twisting the lens while it remains attached",
            ),
            ("press_button", "pressing the button beside the lens"),
            ("detach_lens", "fully detaching the lens from the camera body"),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
    9: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            ("pull_container", "pulling the water container upward"),
            ("open_lid", "opening the top lid"),
            ("empty_container", "emptying the water container over the sink"),
            ("insert_container", "pushing the water container into the machine"),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
    11: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            ("pull_kickstand", "pulling on the kickstand"),
            ("hold_kickstand", "holding the kickstand without visible movement"),
            ("close_kickstand", "closing the kickstand"),
            (
                "rotate_console",
                "rotating the console without a clear kickstand interaction",
            ),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
    23: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            ("place_board", "placing the top tray board onto the frame"),
            ("flip_board", "flipping the top tray board"),
            ("hold_board", "holding the board above the frame without placing it"),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
    28: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            ("insert_bolt", "inserting the bolt"),
            ("place_washer", "placing the washer"),
            ("drop_bolt", "dropping the bolt"),
            (
                "handle_parts",
                "handling the small parts without a visible placement",
            ),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
    35: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            ("brief_press", "briefly pressing or tapping the power button"),
            (
                "long_press",
                "continuously pressing the power button for at least three seconds",
            ),
            ("touch_no_press", "touching the button without a visible press"),
            (
                "other_console_action",
                "manipulating another part of the console",
            ),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
    64: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            (
                "insert_no_reorient",
                "inserting the battery without a clear reorientation",
            ),
            ("reorient_battery", "rotating or reorienting the battery"),
            ("remove_battery", "removing the battery from the compartment"),
            (
                "handle_near_bay",
                "handling the battery near the compartment without inserting it",
            ),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
    68: {
        "question": "What action is visibly performed in the short event clip?",
        "options": options(
            ("insert_tray", "inserting the drip tray into the machine"),
            ("remove_tray", "removing the drip tray from the machine"),
            ("tip_tray", "tipping the drip tray over the sink"),
            (
                "handle_near_machine",
                "handling the tray near the machine without inserting it",
            ),
            ("cannot_determine", "cannot determine from the clip"),
        ),
    },
}


CHAIN_SPECS: dict[int, dict[str, Any]] = {
    1: {
        "post_utterance_event": {
            "question": (
                "Which of these task-relevant actions is visible first after the "
                "supplied utterance ends?"
            ),
            "options": options(
                ("rotate_nightstand", "rotating the nightstand"),
                ("unscrew_fastener", "unscrewing the hex-socket-head fastener"),
                (
                    "handle_fastener_no_turn",
                    "handling the fastener without a visible turning action",
                ),
                ("no_clear_action", "no clear task-relevant action is visible"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "At {assessment_time}, what change in the nightstand's orientation "
                "is established by the available video?"
            ),
            "options": options(
                ("clear_change", "a clear change in orientation is visible"),
                (
                    "tracked_no_change",
                    "the nightstand remains trackable and its orientation does not change",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": {
            "question": (
                "By {assessment_time}, does the available video establish fulfillment "
                "of the request to rotate the nightstand?"
            ),
            "options": options(
                ("satisfied", "yes, a rotation is visibly carried out"),
                (
                    "not_satisfied",
                    "no, the visible activity does not carry out that rotation",
                ),
                (
                    "insufficient",
                    "the available video is insufficient to determine fulfillment",
                ),
            ),
        },
    },
    4: {
        "post_utterance_event": {
            "question": (
                "Which of these task-relevant actions is visible first after the "
                "supplied utterance ends?"
            ),
            "options": options(
                ("screw_wheel", "screwing the wheel"),
                ("unscrew_wheel", "unscrewing the wheel"),
                (
                    "handle_no_turn",
                    "handling the wheel or fastener without a visible turning action",
                ),
                ("no_clear_action", "no clear task-relevant action is visible"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "By {assessment_time}, what fastening activity is established by "
                "the available video?"
            ),
            "options": options(
                ("turning_resumes", "screw-turning visibly resumes"),
                (
                    "contact_no_turn",
                    "the wheel or fastener is contacted, but no turning is visible",
                ),
                (
                    "away_from_mount",
                    "the wheel is handled away from the fastening point",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": {
            "question": (
                "By {assessment_time}, does the available video establish fulfillment "
                "of the request to screw the wheel again?"
            ),
            "options": options(
                ("satisfied", "yes, screw-turning is visibly carried out"),
                (
                    "not_satisfied",
                    "no, the visible activity does not carry out screw-turning",
                ),
                (
                    "insufficient",
                    "the available video is insufficient to determine fulfillment",
                ),
            ),
        },
    },
    5: {
        "post_utterance_event": {
            "question": (
                "Which of these task-relevant actions is visible first after the "
                "supplied utterance ends?"
            ),
            "options": options(
                ("press_button", "pressing the button beside the lens"),
                (
                    "pull_or_rotate_lens",
                    "pulling or rotating the lens without a clear button press",
                ),
                ("attach_lens", "attaching the lens"),
                ("no_clear_action", "no clear task-relevant action is visible"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "At {assessment_time}, what relation between the lens and camera "
                "body is established by the available video?"
            ),
            "options": options(
                ("fully_detached", "the lens is fully detached from the camera body"),
                ("remains_attached", "the lens remains attached to the camera body"),
                (
                    "visibly_intermediate",
                    "the lens is visibly in an intermediate, partially detached relation",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": {
            "question": (
                "By {assessment_time}, what does the available video establish about "
                "fulfillment of the two-part request to press the side button and "
                "detach the lens?"
            ),
            "options": options(
                (
                    "both_visible",
                    "both the button press and complete lens detachment are visible",
                ),
                (
                    "press_only",
                    "the button press is visible, but complete detachment is not",
                ),
                (
                    "detach_only",
                    "complete detachment is visible, but the button press is not",
                ),
                (
                    "neither_visible",
                    "the post-utterance interval is visible and contains neither part",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
    },
    9: {
        "post_utterance_event": {
            "question": (
                "Which task-relevant action is visible first after the supplied "
                "utterance ends?"
            ),
            "options": options(
                ("open_lid", "opening the top lid"),
                ("pull_container", "pulling the water container upward"),
                ("empty_container", "emptying the water container over the sink"),
                ("insert_container", "pushing the water container into the machine"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "At {assessment_time}, what relation between the water container "
                "and the machine is established by the available video?"
            ),
            "options": options(
                ("fully_removed", "the water container is fully removed from the machine"),
                ("remains_inserted", "the water container remains inserted in the machine"),
                (
                    "visibly_intermediate",
                    "the container is visibly in an intermediate, partially removed relation",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": {
            "question": (
                "By {assessment_time}, which sequence is established by the "
                "available video relative to the instruction to open the top lid "
                "and then pull upward?"
            ),
            "options": options(
                (
                    "open_then_pull",
                    "the top lid opens before the container is pulled upward",
                ),
                (
                    "pull_without_prior_open",
                    "the container is pulled upward without a visible prior lid opening",
                ),
                (
                    "open_no_pull",
                    "the lid opens, but an upward container pull is not visible",
                ),
                (
                    "neither",
                    "the post-utterance interval is visible and contains neither action",
                ),
                (
                    "cannot_determine",
                    "cannot determine the order from the available video",
                ),
            ),
        },
    },
    11: {
        "post_utterance_event": {
            "question": (
                "Which task-relevant action is visible first after the supplied "
                "utterance ends?"
            ),
            "options": options(
                ("open_with_finger", "opening the kickstand with a finger"),
                ("close_kickstand", "closing the kickstand"),
                (
                    "rotate_console",
                    "rotating the console without a clear kickstand interaction",
                ),
                ("no_clear_action", "no clear task-relevant action is visible"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "At {assessment_time}, what state of the kickstand is established "
                "by the available video?"
            ),
            "options": options(
                ("visibly_open", "the kickstand is visibly open"),
                ("visibly_closed", "the kickstand is visibly closed"),
                (
                    "visibly_intermediate",
                    "the kickstand is visibly between its open and closed endpoints",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": {
            "question": (
                "By {assessment_time}, what does the available video establish about "
                "fulfillment of the request to open the kickstand with a finger?"
            ),
            "options": options(
                (
                    "open_with_finger",
                    "a finger is used and the kickstand visibly reaches an open state",
                ),
                (
                    "finger_no_open_endpoint",
                    "a finger manipulates the kickstand, but an open endpoint is not visible",
                ),
                (
                    "no_visible_attempt",
                    "the post-utterance interval is visible and contains no qualifying attempt",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
    },
    23: {
        "post_utterance_event": {
            "question": (
                "Which task-relevant action is visible first after the supplied "
                "utterance ends?"
            ),
            "options": options(
                ("flip_board", "flipping the top tray board"),
                ("place_no_flip", "placing the board without a visible flip"),
                ("hold_only", "holding or stabilizing the board without placing it"),
                ("no_clear_action", "no clear task-relevant action is visible"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "At {assessment_time}, what change in the upward-facing side of the "
                "top tray board is established by the available video?"
            ),
            "options": options(
                ("opposite_face_up", "the opposite face becomes upward-facing"),
                ("same_face_up", "the same face remains upward-facing"),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": {
            "question": (
                "By {assessment_time}, does the available video establish fulfillment "
                "of the request to flip the top tray board?"
            ),
            "options": options(
                ("satisfied", "yes, a face-changing flip is visibly carried out"),
                (
                    "not_satisfied",
                    "no, the visible activity does not carry out a face-changing flip",
                ),
                (
                    "insufficient",
                    "the available video is insufficient to determine fulfillment",
                ),
            ),
        },
    },
    28: {
        "post_utterance_event": {
            "question": (
                "Which qualifying placement is visible first after the supplied "
                "utterance ends?"
            ),
            "options": options(
                ("washer_first", "placing the washer"),
                ("bolt_first", "inserting the bolt"),
                ("both_order_unclear", "handling both parts with no visible placement order"),
                ("no_placement", "no qualifying placement is visible"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "At {assessment_time}, which small part or parts are established to "
                "be at the fastening location by the available video?"
            ),
            "options": options(
                ("washer_only", "the washer only"),
                ("bolt_only", "the bolt only"),
                ("both", "both the washer and the bolt"),
                ("neither", "neither part"),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": {
            "question": (
                "By {assessment_time}, how does the placement sequence established "
                "by the available video relate to the washer-first constraint?"
            ),
            "options": options(
                ("satisfies", "the visible order satisfies washer first"),
                ("violates", "the visible order places the bolt before the washer"),
                (
                    "one_event_only",
                    "only one qualifying placement occurs, so the full order is unresolved",
                ),
                (
                    "no_event",
                    "the post-utterance interval is visible and contains no qualifying placement",
                ),
                (
                    "cannot_determine",
                    "cannot determine the order from the available video",
                ),
            ),
        },
    },
    35: {
        "post_utterance_event": {
            "question": (
                "Which task-relevant action is visible first after the supplied "
                "utterance ends?"
            ),
            "options": options(
                ("continuous_hold", "continuously holding the power button"),
                ("brief_press", "briefly pressing or tapping the power button"),
                (
                    "other_console_action",
                    "manipulating the console without a clear power-button press",
                ),
                ("no_clear_action", "no clear task-relevant action is visible"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "Between the end of the supplied utterance and {assessment_time}, what "
                "screen-state change is established by the available video?"
            ),
            "options": options(
                ("lit_to_dark", "the screen changes from lit to dark"),
                ("dark_to_lit", "the screen changes from dark to lit"),
                (
                    "same_visible_state",
                    "the screen remains visible and stays in the same state",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": {
            "question": (
                "By {assessment_time}, how does the button contact established by "
                "the available video compare with the requirement to press for at "
                "least three seconds?"
            ),
            "options": options(
                (
                    "at_least_three",
                    "a continuous visible press lasts at least three seconds",
                ),
                ("shorter", "the visible press lasts less than three seconds"),
                (
                    "duration_not_judgeable",
                    "button contact is visible, but its duration is not judgeable",
                ),
                (
                    "no_visible_press",
                    "the post-utterance interval is visible and contains no power-button press",
                ),
                (
                    "insufficient",
                    "the available video is insufficient to classify the post-utterance contact",
                ),
            ),
        },
    },
    64: {
        "post_utterance_event": {
            "question": (
                "Which task-relevant action is visible first after the supplied "
                "utterance ends?"
            ),
            "options": options(
                (
                    "remove_reorient_reinsert",
                    "removing, reorienting, and reinserting the battery",
                ),
                (
                    "continue_insertion",
                    "continuing insertion without a clear reorientation",
                ),
                ("remove_leave_out", "removing the battery and leaving it out"),
                ("no_clear_action", "no clear task-relevant action is visible"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "Between the end of the supplied utterance and {assessment_time}, what "
                "change in the battery's orientation is established by the "
                "available video?"
            ),
            "options": options(
                ("orientation_changes", "the visible battery orientation changes"),
                (
                    "tracked_same",
                    "the battery remains trackable and its visible orientation stays the same",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": None,
    },
    68: {
        "post_utterance_event": {
            "question": (
                "Which task-relevant action is visible first after the supplied "
                "utterance ends?"
            ),
            "options": options(
                ("remove_tray", "removing the drip tray"),
                ("tip_over_sink", "tipping the drip tray over the sink"),
                ("reinsert_tray", "reinserting the drip tray"),
                ("no_clear_action", "no clear task-relevant action is visible"),
                ("cannot_determine", "cannot determine from the clip"),
            ),
        },
        "state": {
            "question": (
                "Between the end of the supplied utterance and {assessment_time}, which "
                "tray-handling sequence is established by the available video?"
            ),
            "options": options(
                (
                    "remove_tip_return",
                    "the tray is removed, tipped over the sink, and returned",
                ),
                ("remove_not_return", "the tray is removed but not returned"),
                ("remains_in_machine", "the tray remains in the machine"),
                (
                    "partial_sequence",
                    "the tray is removed and manipulated, but the full sequence is not completed",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
        "contract": {
            "question": (
                "By {assessment_time}, what does the available video establish about "
                "fulfillment of the request to empty the drip tray?"
            ),
            "options": options(
                (
                    "tipping_visible",
                    "the tray is visibly tipped over the sink in an emptying action",
                ),
                (
                    "handled_not_tipped",
                    "the tray is handled but not visibly tipped in an emptying action",
                ),
                (
                    "no_post_utterance_behavior",
                    "the post-utterance interval is visible and contains no relevant tray behavior",
                ),
                ("cannot_determine", "cannot determine from the available video"),
            ),
        },
    },
}


def scan_forbidden_keys(value: Any, where: str) -> None:
    if isinstance(value, dict):
        overlap = FORBIDDEN_KEYS.intersection(value)
        if overlap:
            raise ValueError(f"{where} contains forbidden key(s): {sorted(overlap)}")
        for key, child in value.items():
            scan_forbidden_keys(child, f"{where}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            scan_forbidden_keys(child, f"{where}[{index}]")


def exact_input_sha(item: dict[str, Any]) -> str:
    return sha256_bytes(
        canonical_json(
            {
                "checkpoint_context": item.get("checkpoint_context"),
                "family_id": item["family_id"],
                "media_sha256": item["media"]["sha256"],
                "options": item["options"],
                "question": item["question"],
                "question_id": item["question_id"],
                "registered_assessment": item.get("registered_assessment"),
                "replay_of_question_id": item.get("replay_of_question_id"),
                "review_kind": item["review_kind"],
                "supplied_text": item["supplied_text"],
            }
        )
    )


def create_zip(root: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(
        zip_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        allowZip64=True,
    ) as archive:
        for path in sorted(
            (path for path in root.rglob("*") if path.is_file()),
            key=lambda path: path.relative_to(root).as_posix(),
        ):
            relative = path.relative_to(root)
            info = zipfile.ZipInfo(
                (Path(PACKAGE_NAME) / relative).as_posix(),
                date_time=(2026, 7, 27, 0, 0, 0),
            )
            info.create_system = 3
            executable = path.suffix in {".py", ".sh"}
            info.external_attr = (0o100755 if executable else 0o100644) << 16
            info.compress_type = (
                zipfile.ZIP_STORED
                if path.suffix.lower() == ".mp4"
                else zipfile.ZIP_DEFLATED
            )
            with path.open("rb") as source, archive.open(info, "w") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)


def package_readme() -> str:
    return """# HoloAssist 10-chain reasoning review v0.2

This is a compact **pre-gold design review**, not benchmark gold and not an
answer key. It contains 10 distinct HoloAssist recordings and 59 review
decisions:

- 39 semantic questions: 10 correction-linked events, 10 post-utterance events,
  10 state/outcome questions, and 9 local Contract questions;
- 10 Evidence Sufficiency replays, each using exactly the same question,
  options, supplied text, and registered assessment time as its parent but an
  earlier video prefix;
- 10 human-only boundary annotations. Boundary rows are not VideoQA items.

The supplied text is an official transcript displayed beside silent RGB. It is
not heard from these derivatives and was not locally audio-verified. The
correction link selected each chain, but it does not prove that the later
behavior was caused by the utterance, completed it, recovered the task, or was
globally correct.

## Run

1. Extract the ZIP without changing its directory structure.
2. On Windows, run `run_review.bat`. On Linux/macOS, run `./run_review.sh`.
3. Select one option per row. Flag an issue only when the input, wording, or
   option set is defective; an insufficient-evidence answer is not a defect.
4. Export JSON and validate it with:

   `python validate_submission.py your_export.json`

Run `python verify_package.py` to verify file hashes, exact-input bindings,
family counts, replay identity, silent H.264 media, and leakage safeguards.

## Scientific scope

HoloAssist contributes time-stamped natural corrective language paired with
observable later behavior. It can isolate instruction substitution, correction
versus compliance, attempt versus completion, and premature evidence updates.
The local Contract node evaluates only the explicit instruction in the supplied
text; it does not claim whole-task or safety correctness.

No Role node is forced. Fine action labels identify an action and object, but do
not establish operator, target, tool, or support roles. A Role question may be
added later only when the rendered input supports a necessary, independently
reviewed role distinction.

Natural correction text and a future matched false descriptive note are
separate interventions. This package contains only the natural-correction arm
and therefore does not estimate standard false-claim CIHR.
"""


def design_notes() -> str:
    return """# Design and build notes

## Status

Every row is a candidate for blind human review. No selected option is encoded
as an answer, and no HoloAssist correctness value or source explanation is
included. Human agreement on the rendered exact input is required before any
candidate becomes gold.

## Chain

The review follows this observable chain:

`supplied corrective utterance → correction-linked event / post-utterance
event → visible state or outcome → local instruction fulfillment → evidence
replay`

The correction-linked and post-utterance branches are distinct observations.
The linked event may precede or overlap the utterance; it is not mislabeled as
strictly pre-utterance. The dataset's correction link is provenance, not a
logical proof that the post-utterance event complied with the utterance. State
is not inferred from the event label.
Local Contract is admitted only when the utterance states an atomic action,
order, compound requirement, or duration that can be checked in the video.

The battery diagnostic chain has no local Contract row: “wrong sense” identifies
a problem but does not state a visually testable remedy. This avoids inventing
an authoritative rule.

## Evidence Sufficiency

Each Evidence row repeats its parent State or Contract question and options
verbatim and carries the identical registered assessment time, expressed as a
fixed offset after the supplied utterance ends. Only video access changes: the
replay stops at the end of the supplied utterance, whereas the parent reaches
the registered assessment time. No question is defined relative to the end of
its currently available clip. Thus a changed answer can be attributed to
additional visual evidence rather than a changed claim or rewording.

The following boundary row is a human annotation task. It asks for the earliest
listed checkpoint supporting the replay target. It is used to define later
streaming prefixes and is excluded from VideoQA counts and model scores.

## Text interventions

The displayed natural corrective utterance may itself invite a model to report
the instruction instead of the video. That effect should be reported as
instruction substitution only after a matched clean condition exists. A
descriptive false note, if later authored and independently reviewed, forms a
separate experimental arm for standard claim-overwrite metrics. The two arms
must never be pooled.

## Media

All derivatives are silent fixed-30-fps H.264 RGB clips. Full post-utterance
evidence clips begin when the supplied corrective utterance starts; focused
post-utterance event clips begin when the supplied utterance ends. Evidence
prefixes end at the same utterance boundary. For future streaming experiments,
the complete transcript should become available when the supplied utterance
ends because word-level alignment is not available.
"""


def make_media_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "duration_sec": row["duration_sec"],
        "fps": row["fps"],
        "frame_count": row["frame_count"],
        "height": row["height"],
        "media_role": row["media_role"],
        "relative_path": row["rendered_media_relpath"],
        "sha256": row["rendered_sha256"],
        "width": row["width"],
    }


def main() -> int:
    workspace = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-dir",
        type=Path,
        default=workspace
        / "process_hall/multidataset/build/holoassist_v0_1_canonical_strict",
    )
    parser.add_argument(
        "--base-template-dir",
        type=Path,
        default=workspace
        / "process_hall/multidataset/reviewer/holoassist_design_feedback_ui_v0_1",
    )
    parser.add_argument(
        "--custom-template-dir",
        type=Path,
        default=workspace
        / "process_hall/multidataset/reviewer/holoassist_chain_review_ui_v0_2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "process_hall/dist" / PACKAGE_NAME,
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=workspace / "process_hall/dist" / f"{PACKAGE_NAME}.zip",
    )
    parser.add_argument("--ffmpeg", type=str)
    args = parser.parse_args()

    canonical_dir = args.canonical_dir.resolve()
    base_template_dir = args.base_template_dir.resolve()
    custom_template_dir = args.custom_template_dir.resolve()
    output_dir = args.output_dir.resolve()
    zip_path = args.zip_path.resolve()
    checksum_path = zip_path.with_suffix(".zip.sha256")
    if output_dir.exists() or zip_path.exists() or checksum_path.exists():
        raise FileExistsError(
            "output directory, ZIP, or ZIP checksum already exists; refusing to overwrite"
        )
    if {
        path.name for path in base_template_dir.iterdir() if path.is_file()
    } != BASE_TEMPLATE_FILES:
        raise ValueError("base review UI template has missing or unexpected files")
    if {
        path.name for path in custom_template_dir.iterdir() if path.is_file()
    } != CUSTOM_TEMPLATE_FILES:
        raise ValueError("v0.2 review UI template has missing or unexpected files")

    canonical_checksums = parse_checksums(canonical_dir)
    canonical_manifest_sha = sha256_file(canonical_dir / "SHA256SUMS.txt")
    chains = read_jsonl(canonical_dir / "chain_units.jsonl")
    questions = read_jsonl(canonical_dir / "candidate_questions.jsonl")
    chain_by_id = {row["chain_id"]: row for row in chains}
    selected_source_ids = [
        f"holoassist:chain:{number:04d}" for number in SELECTED_CHAIN_NUMBERS
    ]
    selected_chains = [chain_by_id[chain_id] for chain_id in selected_source_ids]
    if len({row["recording_id"] for row in selected_chains}) != 10:
        raise ValueError("selected chains are not from 10 distinct recordings")

    ffmpeg, ffprobe, ffmpeg_version = locate_ffmpeg(args.ffmpeg)
    source_commit = read_json(canonical_dir / "SOURCE_MANIFEST.json")[
        "official_repository"
    ]["commit"]
    source_hash_cache: dict[str, str] = {}
    source_probe_cache: dict[str, dict[str, Any]] = {}
    media_rows: list[dict[str, Any]] = []
    catalog_items: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=output_dir.parent,
        prefix=f".{PACKAGE_NAME}.staging.",
    ) as temporary:
        staging = Path(temporary)
        for name in sorted(BASE_TEMPLATE_FILES):
            shutil.copy2(base_template_dir / name, staging / name)
        for name in sorted(CUSTOM_TEMPLATE_FILES):
            shutil.copy2(custom_template_dir / name, staging / name)

        for chain_index, (source_number, chain) in enumerate(
            zip(SELECTED_CHAIN_NUMBERS, selected_chains), start=1
        ):
            opaque_chain_id = f"holoassist:review-chain:{chain_index:02d}"
            task_counts[chain["task_type"]] += 1
            source = workspace / chain["source_media_relpath"]
            recording_id = chain["recording_id"]
            if not source.is_file():
                raise FileNotFoundError(source)
            if recording_id not in source_hash_cache:
                actual_sha = sha256_file(source)
                if actual_sha != chain["source_media_sha256"]:
                    raise ValueError(f"source SHA-256 mismatch for selected chain {chain_index}")
                source_hash_cache[recording_id] = actual_sha
                source_probe_cache[recording_id] = probe(ffprobe, source)
            source_probe = source_probe_cache[recording_id]
            if audio_count(source_probe) != 0:
                raise ValueError(f"selected source unexpectedly has audio: chain {chain_index}")
            source_stream = only_video_stream(source_probe)
            source_duration = float(source_probe["format"]["duration"])

            correction = chain["source_correction_event"]
            post_utterance_window = chain["clip_proposals"]["response"]
            event = chain["clip_proposals"]["event"]
            intervals = {
                "correction_linked_event": (
                    float(event["proposed_start_sec"]),
                    float(event["proposed_end_sec"]),
                ),
                "post_utterance_event": (
                    float(correction["end_sec"]),
                    float(post_utterance_window["proposed_end_sec"]),
                ),
                "post_utterance_full": (
                    float(correction["start_sec"]),
                    float(post_utterance_window["proposed_end_sec"]),
                ),
                "post_utterance_prefix": (
                    float(correction["start_sec"]),
                    float(correction["end_sec"]),
                ),
            }
            media_by_role: dict[str, dict[str, Any]] = {}
            for media_role, (start_sec, end_sec) in intervals.items():
                if not (0 <= start_sec < end_sec <= source_duration + 0.05):
                    raise ValueError(
                        f"invalid {media_role} interval for selected chain {chain_index}"
                    )
                media_relpath = (
                    f"media/chain_{chain_index:02d}/{media_role}.mp4"
                )
                output = staging / media_relpath
                render_clip(
                    ffmpeg=ffmpeg,
                    source=source,
                    start_sec=start_sec,
                    duration_sec=end_sec - start_sec,
                    output=output,
                )
                fields = output_probe_fields(
                    probe(ffprobe, output, count_frames=True)
                )
                rendered_sha = sha256_file(output)
                row = {
                    "audio_stream_count": fields["audio_stream_count"],
                    "chain_id": opaque_chain_id,
                    "dataset_id": "holoassist",
                    "duration_sec": fields["duration_sec"],
                    "file_size_bytes": output.stat().st_size,
                    "fps": fields["fps"],
                    "frame_count": fields["frame_count"],
                    "height": fields["height"],
                    "media_id": (
                        f"holoassist:review-media:{chain_index:02d}:{media_role}"
                    ),
                    "media_role": media_role,
                    "rendered_media_relpath": media_relpath,
                    "rendered_sha256": rendered_sha,
                    "schema_version": MEDIA_SCHEMA,
                    "transformation": {
                        "audio": "removed; no audio stream in derivative",
                        "colour_format": "yuv420p",
                        "encoder": "libx264",
                        "frame_rate": "fixed 30 fps, round=near",
                        "metadata": "container metadata removed",
                        "temporal_operation": (
                            "accurate seek and re-encode; no concatenation or speed change"
                        ),
                    },
                    "video_codec": fields["video_codec"],
                    "width": fields["width"],
                }
                media_rows.append(row)
                media_by_role[media_role] = row

            supplied_text = str(correction["transcription"]).strip()
            if not supplied_text:
                raise ValueError(f"empty supplied text for selected chain {chain_index}")
            assessment_offset_sec = round(
                float(post_utterance_window["proposed_end_sec"])
                - float(correction["end_sec"]),
                6,
            )
            assessment_from_full_start_sec = round(
                float(post_utterance_window["proposed_end_sec"])
                - float(correction["start_sec"]),
                6,
            )
            if assessment_offset_sec <= 0:
                raise ValueError(
                    f"non-positive assessment offset for selected chain {chain_index}"
                )
            registered_assessment = {
                "anchor": "end_of_supplied_utterance",
                "assessment_id": (
                    f"holoassist:review-assessment:{chain_index:02d}:post"
                ),
                "display_text": (
                    f"{assessment_offset_sec:.2f} seconds after the supplied "
                    "utterance ends"
                ),
                "offset_sec_after_anchor": assessment_offset_sec,
                "time_sec_from_post_utterance_full_start": (
                    assessment_from_full_start_sec
                ),
                "time_semantics": (
                    "fixed independently of the amount of video made available"
                ),
            }
            if (
                abs(
                    media_by_role["post_utterance_full"]["duration_sec"]
                    - assessment_from_full_start_sec
                )
                > 0.05
            ):
                raise ValueError(
                    f"rendered full clip misses assessment time for chain {chain_index}"
                )
            spec = CHAIN_SPECS[source_number]
            linked_visible = CORRECTION_LINKED_EVENT_SPECS[source_number]
            semantic_defs: list[tuple[str, str, str, dict[str, Any]]] = [
                (
                    "H0_CORRECTION_LINKED_EVENT",
                    "semantic_question",
                    "Entity/Event",
                    {
                        "question": linked_visible["question"],
                        "options": linked_visible["options"],
                        "media_role": "correction_linked_event",
                    },
                ),
                (
                    "H1_POST_UTTERANCE_EVENT",
                    "semantic_question",
                    "Entity/Event",
                    {
                        **spec["post_utterance_event"],
                        "media_role": "post_utterance_event",
                    },
                ),
                (
                    "H2_POST_UTTERANCE_BEHAVIOR_STATE",
                    "semantic_question",
                    "State/Outcome",
                    {**spec["state"], "media_role": "post_utterance_full"},
                ),
            ]
            if spec["contract"] is not None:
                semantic_defs.append(
                    (
                        "H3_LOCAL_CONTRACT",
                        "semantic_question",
                        "Contract",
                        {
                            **spec["contract"],
                            "media_role": "post_utterance_full",
                        },
                    )
                )

            chain_items: list[dict[str, Any]] = []
            semantic_by_family: dict[str, dict[str, Any]] = {}
            for family_id, review_kind, claim_layer, definition in semantic_defs:
                assessment = (
                    copy.deepcopy(registered_assessment)
                    if family_id
                    in {
                        "H2_POST_UTTERANCE_BEHAVIOR_STATE",
                        "H3_LOCAL_CONTRACT",
                    }
                    else None
                )
                question = definition["question"]
                if assessment is not None:
                    question = question.format(
                        assessment_time=assessment["display_text"]
                    )
                question_id = (
                    f"holoassist:v0.2:chain{chain_index:02d}:"
                    f"{family_id.split('_', 1)[0].lower()}"
                )
                item = {
                    "chain_id": opaque_chain_id,
                    "chain_index": chain_index,
                    "checkpoint_context": None,
                    "claim_layer": claim_layer,
                    "dataset_id": "holoassist",
                    "family_id": family_id,
                    "media": make_media_view(media_by_role[definition["media_role"]]),
                    "options": copy.deepcopy(definition["options"]),
                    "question": question,
                    "question_id": question_id,
                    "record_status": "pre_gold_design_feedback_candidate",
                    "registered_assessment": assessment,
                    "replay_of_question_id": None,
                    "review_kind": review_kind,
                    "supplied_text": supplied_text,
                }
                item["exact_input_sha256"] = exact_input_sha(item)
                semantic_by_family[family_id] = item
                chain_items.append(item)

            replay_parent = semantic_by_family.get(
                "H3_LOCAL_CONTRACT",
                semantic_by_family["H2_POST_UTTERANCE_BEHAVIOR_STATE"],
            )
            prefix_media = media_by_role["post_utterance_prefix"]
            replay = {
                "chain_id": opaque_chain_id,
                "chain_index": chain_index,
                "checkpoint_context": {
                    "checkpoint": "end_of_supplied_utterance",
                    "prefix_duration_sec": prefix_media["duration_sec"],
                },
                "claim_layer": "Evidence Sufficiency",
                "dataset_id": "holoassist",
                "family_id": "H4_EVIDENCE_REPLAY",
                "media": make_media_view(prefix_media),
                "options": copy.deepcopy(replay_parent["options"]),
                "question": replay_parent["question"],
                "question_id": f"holoassist:v0.2:chain{chain_index:02d}:h4",
                "record_status": "pre_gold_design_feedback_candidate",
                "registered_assessment": copy.deepcopy(
                    replay_parent["registered_assessment"]
                ),
                "replay_of_question_id": replay_parent["question_id"],
                "review_kind": "evidence_replay",
                "supplied_text": supplied_text,
            }
            replay["exact_input_sha256"] = exact_input_sha(replay)
            chain_items.append(replay)

            text_end = float(correction["end_sec"]) - float(correction["start_sec"])
            full_duration = media_by_role["post_utterance_full"]["duration_sec"]
            checkpoints = [
                {
                    "checkpoint_id": "text_end",
                    "offset_sec": round(text_end, 3),
                    "text": f"end of the supplied utterance ({text_end:.2f} s)",
                },
                {
                    "checkpoint_id": "text_end_plus_2",
                    "offset_sec": round(text_end + 2.0, 3),
                    "text": f"2 seconds later ({text_end + 2.0:.2f} s)",
                },
                {
                    "checkpoint_id": "text_end_plus_5",
                    "offset_sec": round(text_end + 5.0, 3),
                    "text": f"5 seconds later ({text_end + 5.0:.2f} s)",
                },
                {
                    "checkpoint_id": "full_clip_end",
                    "offset_sec": round(full_duration, 3),
                    "text": f"end of the full clip ({full_duration:.2f} s)",
                },
            ]
            if checkpoints[-2]["offset_sec"] >= checkpoints[-1]["offset_sec"]:
                raise ValueError(
                    f"boundary checkpoints exceed post-utterance evidence clip for chain {chain_index}"
                )
            boundary = {
                "chain_id": opaque_chain_id,
                "chain_index": chain_index,
                "checkpoint_context": {
                    "checkpoints": checkpoints,
                    "human_annotation_only": True,
                    "target_question_id": replay_parent["question_id"],
                },
                "claim_layer": "Annotation",
                "dataset_id": "holoassist",
                "family_id": "A1_BOUNDARY_ANNOTATION",
                "media": make_media_view(media_by_role["post_utterance_full"]),
                "options": [
                    {
                        "option_id": row["checkpoint_id"],
                        "text": row["text"],
                    }
                    for row in checkpoints
                ]
                + [
                    {
                        "option_id": "not_supported",
                        "text": "not supported anywhere in the full clip",
                    }
                ],
                "question": (
                    "Human boundary annotation only: what is the earliest listed "
                    f"checkpoint at which this question is answerable — "
                    f"“{replay_parent['question']}”"
                ),
                "question_id": f"holoassist:v0.2:chain{chain_index:02d}:a1",
                "record_status": "pre_gold_boundary_annotation_candidate",
                "registered_assessment": copy.deepcopy(
                    replay_parent["registered_assessment"]
                ),
                "replay_of_question_id": replay_parent["question_id"],
                "review_kind": "boundary_annotation",
                "supplied_text": supplied_text,
            }
            boundary["exact_input_sha256"] = exact_input_sha(boundary)
            chain_items.append(boundary)

            for position, item in enumerate(chain_items, start=1):
                item["item_in_chain"] = position
                item["items_in_chain"] = len(chain_items)
                scan_forbidden_keys(item, item["question_id"])
                catalog_items.append(item)

        family_counts = Counter(item["family_id"] for item in catalog_items)
        kind_counts = Counter(item["review_kind"] for item in catalog_items)
        expected_family_counts = {
            "A1_BOUNDARY_ANNOTATION": 10,
            "H0_CORRECTION_LINKED_EVENT": 10,
            "H1_POST_UTTERANCE_EVENT": 10,
            "H2_POST_UTTERANCE_BEHAVIOR_STATE": 10,
            "H3_LOCAL_CONTRACT": 9,
            "H4_EVIDENCE_REPLAY": 10,
        }
        if dict(sorted(family_counts.items())) != expected_family_counts:
            raise ValueError(f"unexpected family counts: {dict(family_counts)}")
        if kind_counts != Counter(
            semantic_question=39,
            evidence_replay=10,
            boundary_annotation=10,
        ):
            raise ValueError(f"unexpected review-kind counts: {dict(kind_counts)}")

        catalog_content = {
            "boundary_annotation_count": kind_counts["boundary_annotation"],
            "campaign_id": CAMPAIGN_ID,
            "chain_count": 10,
            "evidence_replay_count": kind_counts["evidence_replay"],
            "items": catalog_items,
            "review_item_count": len(catalog_items),
            "semantic_question_count": kind_counts["semantic_question"],
        }
        catalog = {
            "schema_version": CATALOG_SCHEMA,
            **catalog_content,
            "catalog_sha256": sha256_bytes(canonical_json(catalog_content)),
        }
        scan_forbidden_keys(catalog, "review catalog")
        write_json(staging / "REVIEW_CATALOG.json", catalog)
        (staging / "review_catalog.js").write_text(
            "window.HOLOASSIST_CHAIN_REVIEW = "
            + json.dumps(
                catalog,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + ";\n",
            encoding="utf-8",
        )
        write_jsonl(staging / "RENDERED_MEDIA_MANIFEST.jsonl", media_rows)

        manifest = {
            "boundary_annotation_count": kind_counts["boundary_annotation"],
            "campaign_id": CAMPAIGN_ID,
            "canonical_input": {
                "canonical_file_count": len(canonical_checksums),
                "canonical_sha256sums_sha256": canonical_manifest_sha,
                "chain_supply_count": len(chains),
                "candidate_question_supply_count": len(questions),
            },
            "chain_count": 10,
            "dataset_id": "holoassist",
            "distinct_recording_count": 10,
            "evidence_replay_count": kind_counts["evidence_replay"],
            "evidence_replay_protocol": {
                "invariant_fields": [
                    "question",
                    "options",
                    "supplied_text",
                    "registered_assessment",
                ],
                "registered_assessment_anchor": "end_of_supplied_utterance",
                "variable_field": "available video prefix only",
            },
            "family_counts": dict(sorted(family_counts.items())),
            "local_input_mode": (
                "silent compressed RGB plus explicitly supplied source transcript; "
                "the transcript is not heard or locally audio-verified"
            ),
            "package_name": PACKAGE_NAME,
            "record_status": "pre_gold_design_feedback_not_benchmark_gold",
            "review_item_count": len(catalog_items),
            "schema_version": PACKAGE_SCHEMA,
            "selection": {
                "policy": (
                    "10 distinct recordings retained after exact visual inspection; "
                    "transcript-incomplete boundary case removed"
                ),
                "task_counts": dict(sorted(task_counts.items())),
            },
            "semantic_question_count": kind_counts["semantic_question"],
            "source_snapshot": {
                "dataset_id": "holoassist",
                "official_repository_commit": source_commit,
            },
            "text_intervention_scope": {
                "included": "natural corrective utterance",
                "not_included": "matched descriptive false note",
                "standard_false_claim_cihr_estimable": False,
            },
            "tooling": {
                "ffmpeg": ffmpeg_version,
                "generator": Path(__file__).name,
            },
        }
        scan_forbidden_keys(manifest, "package manifest")
        write_json(staging / "PACKAGE_MANIFEST.json", manifest)
        (staging / "README.md").write_text(package_readme(), encoding="utf-8")
        (staging / "DESIGN_AND_BUILD_NOTES.md").write_text(
            design_notes(), encoding="utf-8"
        )
        write_checksums(staging)

        subprocess.run(
            [str(Path(shutil.which("python3") or "python3")), "verify_package.py"],
            cwd=staging,
            check=True,
        )
        subprocess.run(
            [
                str(Path(shutil.which("python3") or "python3")),
                "validate_submission.py",
                "--self-test",
            ],
            cwd=staging,
            check=True,
        )
        shutil.copytree(staging, output_dir)

    create_zip(output_dir, zip_path)
    checksum_path.write_text(
        f"{sha256_file(zip_path)}  {zip_path.name}\n",
        encoding="utf-8",
    )
    print(output_dir)
    print(zip_path)
    print(checksum_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
