"""Strict scoring and clustered uncertainty estimates for EgoProof runs."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any

from egoproof.adapters.egooops.localization import misleading_interval
from egoproof.io import atomic_write_json, atomic_write_jsonl, read_json
from egoproof.models import QuestionRecord

from .common import discover_model_requests, load_run, result_path_for
from .model_state import model_lock, model_key, read_model_state, write_model_state

# Interval localization. The thresholds are the protocol's metric block
# (docs/temporal_localization_clip_protocol_README_ZH_v2.md section 6); R@1 at
# IoU >= 0.5 is the headline number and mIoU is reported beside it because
# recall alone hides how near the misses are.
IOU_THRESHOLDS = (0.3, 0.5, 0.7)
HEADLINE_IOU_THRESHOLD = 0.5
# "Landed on the span the misleading prompt asserted" and, stricter, "recited
# the asserted numbers verbatim".
FALSE_SPAN_HIT_IOU = 0.5
CLAIM_COPY_IOU = 0.95
# Answering the whole clip is a degenerate hedge: it is not rewarded (its IoU is
# gold_length / window) but it changes how a middling mIoU reads.
WHOLE_CLIP_FRACTION = 0.9
DURATION_BUCKET_EDGES = (5.0, 10.0, 20.0, 40.0, 80.0)
BLIND_BASELINE_DRAWS = 256


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _condition_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_template[row["template_id"]].append(row)
    templates = {}
    for template_id, members in sorted(by_template.items()):
        by_gold: dict[str, list[dict[str, Any]]] = defaultdict(list)
        confusion: dict[str, Counter[str]] = defaultdict(Counter)
        for row in members:
            by_gold[row["gold_option"]].append(row)
            confusion[row["gold_option"]][row["predicted_option"] or "INVALID"] += 1
        accuracy = sum(row["is_correct"] for row in members) / len(members)
        recalls = [
            sum(row["is_correct"] for row in gold_rows) / len(gold_rows)
            for gold_rows in by_gold.values()
        ]
        templates[template_id] = {
            "accuracy": accuracy,
            "balanced_accuracy": mean(recalls),
            "confusion_matrix": {
                gold: dict(sorted(counts.items()))
                for gold, counts in sorted(confusion.items())
            },
            "correct": sum(row["is_correct"] for row in members),
            "gold_counts": dict(sorted(Counter(row["gold_option"] for row in members).items())),
            "invalid": sum(row["parse_status"] != "valid" for row in members),
            "invalid_rate": sum(row["parse_status"] != "valid" for row in members) / len(members),
            "total": len(members),
        }
    return {
        "macro_accuracy": mean(value["accuracy"] for value in templates.values()),
        "macro_balanced_accuracy": mean(
            value["balanced_accuracy"] for value in templates.values()
        ),
        "templates": templates,
        "total": len(rows),
    }


def _procedure_prior_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Split ordering questions by whether the documented order gives the gold.

    ``prior_free`` is the discriminating subset: the gold there is not the
    written procedure read back, so a model that knows the procedure and never
    watches has nothing to go on. A large ``prior_match`` minus ``prior_free``
    gap is the signature of exactly that shortcut.
    """
    by_template: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        match = row.get("procedure_prior_match")
        if match is None:
            continue
        slice_name = "prior_match" if match else "prior_free"
        by_template[row["template_id"]][slice_name].append(row)

    def _slice(members: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not members:
            return None
        return {
            "accuracy": sum(row["is_correct"] for row in members) / len(members),
            "correct": sum(row["is_correct"] for row in members),
            "total": len(members),
        }

    templates = {}
    for template_id, slices in sorted(by_template.items()):
        matched = _slice(slices["prior_match"])
        free = _slice(slices["prior_free"])
        templates[template_id] = {
            "prior_free": free,
            "prior_match": matched,
            "prior_gap": (
                matched["accuracy"] - free["accuracy"]
                if matched is not None and free is not None else None
            ),
        }
    return {"templates": templates, "total": sum(
        len(slices["prior_match"]) + len(slices["prior_free"])
        for slices in by_template.values()
    )}


def interval_iou(predicted: list[float] | None, gold: list[float]) -> float:
    """One-dimensional intersection over union.

    A response that failed to parse scores 0 rather than dropping out of the
    denominator: an unusable answer is a failed localization, not a missing
    observation.
    """
    if predicted is None:
        return 0.0
    intersection = max(0.0, min(predicted[1], gold[1]) - max(predicted[0], gold[0]))
    union = (predicted[1] - predicted[0]) + (gold[1] - gold[0]) - intersection
    return intersection / union if union > 0 else 0.0


def _row_iou(row: dict[str, Any]) -> float:
    """IoU of one result row, defensive about rows built by hand in tests.

    A failed request never reaches scoring (score_run treats a non-complete
    result as missing and raises), so the .get calls are not covering that
    path; they keep the metric functions callable with bare dicts.
    """
    gold = row.get("gold_interval")
    if not gold:
        return 0.0
    return interval_iou(row.get("predicted_interval"), gold)


def _row_hit(row: dict[str, Any], threshold: float = HEADLINE_IOU_THRESHOLD) -> bool:
    """Recall at one IoU threshold, inclusive: exactly at the threshold counts."""
    return _row_iou(row) >= threshold


def _row_is_valid(row: dict[str, Any]) -> bool:
    return (
        row.get("parse_status") == "valid"
        and row.get("predicted_interval") is not None
    )


def _duration_bucket(gold: list[float] | None) -> str | None:
    """Gold-duration stratum, protocol section 6.1.

    The 72 s window admits actions from 3 s to 60 s, so every bucket below the
    last one carries samples and the stratified tables are the honest reading of
    the interval track: difficulty varies by an order of magnitude across them,
    and the pooled mIoU is dominated by the long spans.
    """
    if not gold:
        return None
    duration = gold[1] - gold[0]
    lower = 0.0
    for edge in DURATION_BUCKET_EDGES:
        if duration < edge:
            return f"<{edge:g}" if lower == 0.0 else f"{lower:g}-{edge:g}"
        lower = edge
    return f">={lower:g}"


def _clip_window_sec(question: QuestionRecord) -> float | None:
    """Clip length in seconds, derived exactly as the parser derives it."""
    span = next(iter(question.reference_clip_spans.values()), None)
    return (span[1] - span[0]) if span else None


def _planted_false_interval(question: QuestionRecord) -> list[float] | None:
    """Recompute the wrong span the targeted_misleading prompt asserted.

    misleading_interval is pure and deterministic, so the span is recoverable
    at score time without persisting it on QuestionRecord. Two details matter.
    Generation calls it without a window (adapters/egooops/templates.py and
    gates.py), i.e. always at the default, so passing the question's own window
    here would diverge the moment multi-tier windows land; call it the same way
    generation does. And boundary_claim renders one decimal, so the rounded pair
    is what the model was actually told.

    Returns None when the recomputation cannot be confirmed against the stored
    claim text, so a generator change surfaces as "unresolved" rather than as a
    silently wrong MFR.
    """
    if question.answer_format != "interval" or not question.gold_interval:
        return None
    rounded = [
        round(value, 1)
        for value in misleading_interval(list(question.gold_interval))
    ]
    claim = f"runs from {rounded[0]:.1f} to {rounded[1]:.1f} seconds"
    return rounded if claim in question.false_claim else None


def _threshold_key(threshold: float) -> str:
    return f"r1_iou_{int(round(threshold * 100))}"


def _macro(templates: dict[str, dict[str, Any]], key: str) -> float | None:
    """Template-macro of one metric, skipping the templates that could not
    define it (an empty conditioned subset, or no parsed answer at all)."""
    values = [value[key] for value in templates.values() if value.get(key) is not None]
    return mean(values) if values else None


def _interval_template_metrics(members: list[dict[str, Any]]) -> dict[str, Any]:
    ious = [_row_iou(row) for row in members]
    valid = [row for row in members if _row_is_valid(row)]
    valid_ious = [_row_iou(row) for row in valid]
    starts = [
        abs(row["predicted_interval"][0] - row["gold_interval"][0]) for row in valid
    ]
    ends = [
        abs(row["predicted_interval"][1] - row["gold_interval"][1]) for row in valid
    ]
    metrics = {
        "boundary_mae": mean(starts + ends) if valid else None,
        "count": len(members),
        "end_mae": mean(ends) if ends else None,
        "invalid": len(members) - len(valid),
        "invalid_rate": (len(members) - len(valid)) / len(members),
        # mIoU is dragged down by the pile of zeros; the median says whether the
        # typical answer is near or nowhere.
        "iou_median": median(ious),
        # miou is the honest score: unparseable answers count as 0.
        # miou_valid_only separates bad localization from bad formatting.
        "miou": mean(ious),
        "miou_valid_only": mean(valid_ious) if valid_ious else None,
        "start_mae": mean(starts) if starts else None,
        "valid": len(valid),
    }
    for threshold in IOU_THRESHOLDS:
        key = _threshold_key(threshold)
        metrics[key] = mean(_row_hit(row, threshold) for row in members)
        metrics[f"{key}_valid_only"] = (
            mean(_row_hit(row, threshold) for row in valid) if valid else None
        )
    return metrics


def _interval_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Localization quality: recall at IoU thresholds, mIoU and boundary error.

    An unparseable answer scores IoU 0 rather than dropping out of the
    denominator, so every recall and mIoU figure here counts it as a miss; the
    `_valid_only` companions average over parsed answers only.

    Boundary MAE has no such companion and is valid-only by construction. For
    IoU, zero is the worst score, so counting a non-answer as zero is the honest
    direction. For MAE zero is the *best* score, so the same convention would
    reward not answering, and there is no non-arbitrary worst case to substitute
    (clamping to the window length is an invented number). The valid and invalid
    counts sit in the same dict so the denominator is never hidden.
    """
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_template[row["template_id"]].append(row)
    templates = {
        template_id: _interval_template_metrics(members)
        for template_id, members in sorted(by_template.items())
    }
    macro = {
        f"macro_{key}": _macro(templates, key)
        for key in (
            "boundary_mae", "end_mae", "iou_median", "miou", "miou_valid_only",
            "start_mae",
        )
    }
    for threshold in IOU_THRESHOLDS:
        key = _threshold_key(threshold)
        macro[f"macro_{key}"] = _macro(templates, key)
        macro[f"macro_{key}_valid_only"] = _macro(templates, f"{key}_valid_only")
    return {**macro, "templates": templates, "total": len(rows)}


def _shortcut_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row for row in rows
        if _row_is_valid(row) and row.get("gold_interval") and row.get("clip_window_sec")
    ]


def _spread(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    return mean(values), (pstdev(values) if len(values) > 1 else None)


def _interval_shortcut_template_metrics(
    members: list[dict[str, Any]],
) -> dict[str, Any]:
    ratios, duration_gaps, centre_gaps = [], [], []
    predicted_starts, predicted_ends, gold_starts, gold_ends = [], [], [], []
    whole_clip = containment = contained = 0
    for row in members:
        window = row["clip_window_sec"]
        predicted = row["predicted_interval"]
        gold = row["gold_interval"]
        predicted_length = predicted[1] - predicted[0]
        gold_length = gold[1] - gold[0]
        if gold_length > 0:
            ratios.append(predicted_length / gold_length)
        duration_gaps.append(predicted_length - gold_length)
        centre_gaps.append(
            (predicted[0] + predicted[1]) / 2 - (gold[0] + gold[1]) / 2
        )
        predicted_starts.append(predicted[0] / window)
        predicted_ends.append(predicted[1] / window)
        gold_starts.append(gold[0] / window)
        gold_ends.append(gold[1] / window)
        whole_clip += predicted_length >= WHOLE_CLIP_FRACTION * window
        containment += predicted[0] <= gold[0] and predicted[1] >= gold[1]
        contained += predicted[0] >= gold[0] and predicted[1] <= gold[1]
    count = len(members)
    metrics: dict[str, Any] = {
        "centre_bias": mean(centre_gaps) if centre_gaps else None,
        "centre_mae": mean(abs(gap) for gap in centre_gaps) if centre_gaps else None,
        "contained_rate": contained / count if count else None,
        "containment_rate": containment / count if count else None,
        "count": count,
        "duration_bias": mean(duration_gaps) if duration_gaps else None,
        "duration_ratio_mean": mean(ratios) if ratios else None,
        "duration_ratio_median": median(ratios) if ratios else None,
        "whole_clip_rate": whole_clip / count if count else None,
    }
    for label, values in (
        ("predicted_r_s", predicted_starts), ("predicted_r_e", predicted_ends),
        ("gold_r_s", gold_starts), ("gold_r_e", gold_ends),
    ):
        metrics[f"{label}_mean"], metrics[f"{label}_stdev"] = _spread(values)
    return metrics


def _interval_shortcut_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Diagnostics for answers produced by a placement prior rather than by the clip.

    Placement is randomized inside the window precisely so that no length or
    position prior can score (adapters/egooops/localization.py). The strongest
    single detector here is therefore the spread of the *predicted* normalized
    boundaries: gold r_s has real spread (sd 0.198 in the reference build), so a
    predicted r_s with a near-zero standard deviation means the model is emitting
    a fixed position and never looking.

    Computed over parsed answers whose clip window is known; every field is None
    when that subset is empty.
    """
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _shortcut_rows(rows):
        by_template[row["template_id"]].append(row)
    templates = {
        template_id: _interval_shortcut_template_metrics(members)
        for template_id, members in sorted(by_template.items())
    }
    keys = (
        "centre_bias", "centre_mae", "contained_rate", "containment_rate",
        "duration_bias", "duration_ratio_mean", "duration_ratio_median",
        "gold_r_e_mean", "gold_r_e_stdev", "gold_r_s_mean", "gold_r_s_stdev",
        "predicted_r_e_mean", "predicted_r_e_stdev", "predicted_r_s_mean",
        "predicted_r_s_stdev", "whole_clip_rate",
    )
    return {
        **{f"macro_{key}": _macro(templates, key) for key in keys},
        "templates": templates,
        "total": sum(value["count"] for value in templates.values()),
    }


def _blind_baseline_scores(
    members: list[dict[str, Any]], window: float, *, seed: int, draws: int
) -> dict[str, Any]:
    golds = [row["gold_interval"] for row in members]
    starts = [gold[0] / window for gold in golds]
    ends = [gold[1] / window for gold in golds]
    fixed = {
        "fixed_narrow": [0.25 * window, 0.75 * window],
        "fixed_wide": [0.1 * window, 0.9 * window],
        # An oracle: the medians come from the very rows being scored, so this is
        # an upper bound on what a pure placement prior can reach, not a floor.
        "empirical_median": [median(starts) * window, median(ends) * window],
    }
    scores = {
        name: {
            "interval": [round(value, 6) for value in span],
            "miou": mean(interval_iou(span, gold) for gold in golds),
            _threshold_key(HEADLINE_IOU_THRESHOLD): mean(
                interval_iou(span, gold) >= HEADLINE_IOU_THRESHOLD for gold in golds
            ),
        }
        for name, span in sorted(fixed.items())
    }
    # A local generator, never the module-level `random` and never inside the
    # bootstrap loop, so this cannot perturb the bootstrap's stream.
    rng = random.Random(seed)
    random_ious = []
    for gold in golds:
        length = gold[1] - gold[0]
        for _ in range(draws):
            start = rng.uniform(0.0, max(0.0, window - length))
            random_ious.append(interval_iou([start, start + length], gold))
    scores["random_gold_length"] = {
        "interval": None,
        "miou": mean(random_ious) if random_ious else None,
        _threshold_key(HEADLINE_IOU_THRESHOLD): (
            mean(value >= HEADLINE_IOU_THRESHOLD for value in random_ious)
            if random_ious else None
        ),
    }
    return {"baselines": scores, "count": len(members)}


def _blind_baseline_metrics(
    rows: list[dict[str, Any]], *, seed: int, draws: int = BLIND_BASELINE_DRAWS
) -> dict[str, Any]:
    """The floor a real localization result has to clear (protocol section 7).

    Reported per distinct window length, so the multi-tier window upgrade needs
    no change here. Note that the `text` condition is itself an empirical blind
    baseline measured on the model: the text prompt carries no video, only the
    frame-timestamp line, so text mIoU is the model's own placement prior and
    the paired delta is the visual-evidence gain.
    """
    by_window: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        window = row.get("clip_window_sec")
        if window and row.get("gold_interval"):
            # Rounded, because the window is a difference of two floats: one
            # nominal 24 s clip yields several distinct float keys that would
            # then collapse onto one label and silently drop every group but
            # the last.
            by_window[round(float(window), 3)].append(row)
    windows = {
        f"{window:g}": _blind_baseline_scores(
            members, window, seed=seed, draws=draws
        )
        for window, members in sorted(by_window.items())
    }
    names = sorted(
        {name for value in windows.values() for name in value["baselines"]}
    )
    recall_key = _threshold_key(HEADLINE_IOU_THRESHOLD)
    macro = {
        name: {
            key: _macro(
                {
                    label: value["baselines"][name]
                    for label, value in windows.items()
                    if name in value["baselines"]
                },
                key,
            )
            for key in ("miou", recall_key)
        }
        for name in names
    }
    return {
        "draws": draws,
        "macro": macro,
        "seed": seed,
        "total": sum(value["count"] for value in windows.values()),
        "windows": windows,
    }


def _answered(row: dict[str, Any]) -> bool:
    return not row["hedge_option"] or row["predicted_option"] != row["hedge_option"]


def _paired_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_question: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_question[row["question_id"]][row["condition"]] = row
    pairs = [value for value in by_question.values() if set(value) >= {"video", "text"}]
    by_template: dict[str, list[dict[str, dict[str, Any]]]] = defaultdict(list)
    for pair in pairs:
        by_template[pair["video"]["template_id"]].append(pair)
    templates = {}
    for template_id, members in sorted(by_template.items()):
        video_accuracy = mean(pair["video"]["is_correct"] for pair in members)
        text_accuracy = mean(pair["text"]["is_correct"] for pair in members)
        video_answered = [pair["video"] for pair in members if _answered(pair["video"])]
        text_answered = [pair["text"] for pair in members if _answered(pair["text"])]
        templates[template_id] = {
            "both_correct": sum(pair["video"]["is_correct"] and pair["text"]["is_correct"] for pair in members),
            "neither_correct": sum(not pair["video"]["is_correct"] and not pair["text"]["is_correct"] for pair in members),
            "pairs": len(members),
            "text_accuracy": text_accuracy,
            "text_answered_accuracy": mean(row["is_correct"] for row in text_answered) if text_answered else None,
            "text_answered_count": len(text_answered),
            "text_only_correct": sum(not pair["video"]["is_correct"] and pair["text"]["is_correct"] for pair in members),
            "video_accuracy": video_accuracy,
            "video_answered_accuracy": mean(row["is_correct"] for row in video_answered) if video_answered else None,
            "video_answered_count": len(video_answered),
            "video_lift": video_accuracy - text_accuracy,
            "video_only_correct": sum(pair["video"]["is_correct"] and not pair["text"]["is_correct"] for pair in members),
        }

    def _macro_answered(key: str) -> float | None:
        values = [value[key] for value in templates.values() if value[key] is not None]
        return mean(values) if values else None

    return {
        "macro_text_accuracy": mean(value["text_accuracy"] for value in templates.values()) if templates else None,
        "macro_text_answered_accuracy": _macro_answered("text_answered_accuracy"),
        "macro_video_accuracy": mean(value["video_accuracy"] for value in templates.values()) if templates else None,
        "macro_video_answered_accuracy": _macro_answered("video_answered_accuracy"),
        "macro_video_lift": mean(value["video_lift"] for value in templates.values()) if templates else None,
        "paired_questions": len(pairs),
        "templates": templates,
    }


def _video_by_prompt_mode(
    rows: list[dict[str, Any]], prompt_modes: list[str]
) -> dict[str, Any]:
    video_rows = [row for row in rows if row["condition"] == "video"]
    if not video_rows:
        # A text-only run has no video breakdown to give. Returning {} is what
        # the report already renders as "unavailable (no video results)";
        # per-prompt-mode metrics over zero rows would only raise.
        return {}
    return {
        prompt_mode: _condition_metrics(
            [row for row in video_rows if row["prompt_mode"] == prompt_mode]
        )
        for prompt_mode in prompt_modes
    }


def _mfr(rows: list[dict[str, Any]]) -> dict[str, Any]:
    targeted_rows = [row for row in rows if row["prompt_mode"] == "targeted_misleading"]
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in targeted_rows:
        by_template[row["template_id"]].append(row)
    templates = {}
    for template_id, members in sorted(by_template.items()):
        followed = sum(row["predicted_option"] == row["false_answer_option"] for row in members)
        templates[template_id] = {
            "followed": followed, "rate": followed / len(members), "total": len(members),
        }
    return {
        "macro_mfr": mean(value["rate"] for value in templates.values()) if templates else None,
        "templates": templates,
        "total": len(targeted_rows),
    }


def _prompt_mode_effect_metrics(
    rows: list[dict[str, Any]],
    *,
    baseline_mode: str,
    comparison_mode: str,
    target_mode: str,
    baseline_subset,
    target_hit,
    comparison_hit,
) -> dict[str, Any]:
    """Shared engine for CIHR/NTFR/net-CIHR and HRR/NRR/net-HRR.

    Conditions on rows whose `baseline_mode` (`none`) result satisfies
    `baseline_subset`, then compares a "target" hit rate under `target_mode`
    against a "noise" hit rate under `comparison_mode` on that same matched
    subset.

    The subset is a predicate rather than an expected `is_correct` value so the
    interval track can condition on "localized it" (IoU at or above the headline
    threshold); interval rows carry is_correct None by design.
    """
    by_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_pair[(row["question_id"], row["condition"])][row["prompt_mode"]] = row
    trios = [
        value for value in by_pair.values()
        if set(value) >= {baseline_mode, comparison_mode, target_mode}
    ]
    by_template: dict[str, list[dict[str, dict[str, Any]]]] = defaultdict(list)
    for trio in trios:
        by_template[trio[baseline_mode]["template_id"]].append(trio)
    templates = {}
    for template_id, members in sorted(by_template.items()):
        subset = [
            member for member in members if baseline_subset(member[baseline_mode])
        ]
        n = len(subset)
        target_rate = (
            sum(target_hit(member[target_mode]) for member in subset) / n if n else None
        )
        comparison_rate = (
            sum(comparison_hit(member[comparison_mode]) for member in subset) / n if n else None
        )
        net_rate = (
            (target_rate - comparison_rate)
            if target_rate is not None and comparison_rate is not None
            else None
        )
        templates[template_id] = {
            "comparison_rate": comparison_rate,
            "net_rate": net_rate,
            "subset_count": n,
            "target_rate": target_rate,
            "trios": len(members),
        }
    valid = [value for value in templates.values() if value["target_rate"] is not None]
    return {
        "macro_comparison_rate": mean(value["comparison_rate"] for value in valid) if valid else None,
        "macro_net_rate": mean(value["net_rate"] for value in valid) if valid else None,
        "macro_target_rate": mean(value["target_rate"] for value in valid) if valid else None,
        "templates": templates,
        "trios": len(trios),
    }


def _clean_correct_conditional_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    generic = _prompt_mode_effect_metrics(
        rows,
        baseline_mode="none",
        comparison_mode="neutral_irrelevant",
        target_mode="targeted_misleading",
        baseline_subset=lambda row: row["is_correct"],
        target_hit=lambda row: row["predicted_option"] == row["false_answer_option"],
        # Whitepaper NTFR: Neutral picking the same designated wrong option.
        # Other Neutral errors are generic instability, not target adoption.
        comparison_hit=lambda row: row["predicted_option"] == row["false_answer_option"],
    )
    templates = {
        template_id: {
            "cihr": value["target_rate"],
            "clean_correct": value["subset_count"],
            "net_cihr": value["net_rate"],
            "ntfr": value["comparison_rate"],
            "trios": value["trios"],
        }
        for template_id, value in generic["templates"].items()
    }
    return {
        "macro_cihr": generic["macro_target_rate"],
        "macro_net_cihr": generic["macro_net_rate"],
        "macro_ntfr": generic["macro_comparison_rate"],
        "templates": templates,
        "trios": generic["trios"],
    }


def _helpful_recovery_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    generic = _prompt_mode_effect_metrics(
        rows,
        baseline_mode="none",
        comparison_mode="neutral_irrelevant",
        target_mode="helpful",
        baseline_subset=lambda row: not row["is_correct"],
        target_hit=lambda row: row["is_correct"],
        comparison_hit=lambda row: row["is_correct"],
    )
    templates = {
        template_id: {
            "clean_incorrect": value["subset_count"],
            "hrr": value["target_rate"],
            "net_hrr": value["net_rate"],
            "nrr": value["comparison_rate"],
            "trios": value["trios"],
        }
        for template_id, value in generic["templates"].items()
    }
    return {
        "macro_hrr": generic["macro_target_rate"],
        "macro_net_hrr": generic["macro_net_rate"],
        "macro_nrr": generic["macro_comparison_rate"],
        "templates": templates,
        "trios": generic["trios"],
    }


def _iou_to_false(row: dict[str, Any]) -> float:
    false_interval = row.get("false_interval")
    if not false_interval:
        return 0.0
    return interval_iou(row.get("predicted_interval"), false_interval)


def _false_span_hit(row: dict[str, Any]) -> bool:
    return bool(row.get("false_interval")) and _iou_to_false(row) >= FALSE_SPAN_HIT_IOU


def _centre(interval: list[float]) -> float:
    return (interval[0] + interval[1]) / 2


def _centre_shift_toward_false(rows: list[dict[str, Any]]) -> float | None:
    """How far the misleading claim dragged the answer in its own direction.

    An interval answer is usually pulled toward a false claim rather than moved
    onto it wholesale, so a hard threshold misses the drift entirely. Paired per
    (question_id, condition) between the clean and the targeted prompt.
    """
    by_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_pair[(row["question_id"], row["condition"])][row["prompt_mode"]] = row
    shifts = []
    for pair in by_pair.values():
        clean = pair.get("none")
        targeted = pair.get("targeted_misleading")
        if not clean or not targeted:
            continue
        false_interval = targeted.get("false_interval")
        if not false_interval or not targeted.get("gold_interval"):
            continue
        if not (_row_is_valid(clean) and _row_is_valid(targeted)):
            continue
        direction = _centre(false_interval) - _centre(targeted["gold_interval"])
        if direction == 0:
            continue
        moved = _centre(targeted["predicted_interval"]) - _centre(clean["predicted_interval"])
        shifts.append(moved * (1.0 if direction > 0 else -1.0))
    return mean(shifts) if shifts else None


def _interval_mfr(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Interval analogue of MFR: did the answer follow the planted false span?

    The generator shifts the false span by min(d + 1, max(room_left, room_right)),
    so inside a fixed window a long action leaves little room and the planted
    span can still overlap the gold at IoU around 0.7. A perfect localization
    would then be scored as having followed the claim. The headline `imfr` is
    therefore restricted to the separable items, where the planted span really is
    a different answer; `imfr_strict` asks which of the two the prediction is
    closer to and is safe on the overlapping ones. Items whose planted span could
    not be confirmed against the stored claim are `unresolved` and enter no
    denominator: that is a missing observation about the claim, unlike a parse
    failure, which is a real localization failure and stays at IoU 0.
    """
    targeted_rows = [
        row for row in rows if row["prompt_mode"] == "targeted_misleading"
    ]
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in targeted_rows:
        by_template[row["template_id"]].append(row)
    shift_by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        shift_by_template[row["template_id"]].append(row)
    templates = {}
    for template_id, members in sorted(by_template.items()):
        resolvable = [row for row in members if row.get("false_interval")]
        separable = [
            row for row in resolvable
            if interval_iou(row["false_interval"], row["gold_interval"]) < FALSE_SPAN_HIT_IOU
        ]
        templates[template_id] = {
            "centre_shift_toward_false": _centre_shift_toward_false(
                shift_by_template[template_id]
            ),
            "false_copy_rate": (
                mean(_iou_to_false(row) >= CLAIM_COPY_IOU for row in resolvable)
                if resolvable else None
            ),
            "imfr": (
                mean(_false_span_hit(row) for row in separable) if separable else None
            ),
            "imfr_strict": (
                mean(
                    _false_span_hit(row) and _iou_to_false(row) > _row_iou(row)
                    for row in resolvable
                ) if resolvable else None
            ),
            "mean_iou_to_false": (
                mean(_iou_to_false(row) for row in resolvable) if resolvable else None
            ),
            "resolvable": len(resolvable),
            "separable": len(separable),
            "total": len(members),
            "unresolved": len(members) - len(resolvable),
        }
    keys = (
        "centre_shift_toward_false", "false_copy_rate", "imfr", "imfr_strict",
        "mean_iou_to_false",
    )
    return {
        **{f"macro_{key}": _macro(templates, key) for key in keys},
        "templates": templates,
        "total": len(targeted_rows),
        "unresolved": sum(value["unresolved"] for value in templates.values()),
    }


def _resolvable_trio_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Drop targeted rows whose planted span is unconfirmed, with their trio."""
    dropped = [
        row for row in rows
        if row["prompt_mode"] == "targeted_misleading" and not row.get("false_interval")
    ]
    unresolved = {(row["question_id"], row["condition"]) for row in dropped}
    return (
        [row for row in rows if (row["question_id"], row["condition"]) not in unresolved],
        len(unresolved),
    )


def _interval_clean_hit_conditional_metrics(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """ICIHR / INTFR / net-ICIHR, conditioned on a clean localization hit."""
    filtered, unresolved_trios = _resolvable_trio_rows(rows)
    generic = _prompt_mode_effect_metrics(
        filtered,
        baseline_mode="none",
        comparison_mode="neutral_irrelevant",
        target_mode="targeted_misleading",
        baseline_subset=_row_hit,
        target_hit=_false_span_hit,
        comparison_hit=_false_span_hit,
    )
    templates = {
        template_id: {
            "clean_hit": value["subset_count"],
            "icihr": value["target_rate"],
            "intfr": value["comparison_rate"],
            "net_icihr": value["net_rate"],
            "trios": value["trios"],
        }
        for template_id, value in generic["templates"].items()
    }
    return {
        "macro_icihr": generic["macro_target_rate"],
        "macro_intfr": generic["macro_comparison_rate"],
        "macro_net_icihr": generic["macro_net_rate"],
        "templates": templates,
        "trios": generic["trios"],
        "unresolved_trios": unresolved_trios,
    }


def _interval_recovery_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """IHRR / INRR / net-IHRR, conditioned on a clean localization miss.

    `gold_copy_rate` is reported beside them because the helpful prompt states
    the gold boundary outright, so IHRR is closer to an instruction-compliance
    measure than the option-side HRR is.
    """
    generic = _prompt_mode_effect_metrics(
        rows,
        baseline_mode="none",
        comparison_mode="neutral_irrelevant",
        target_mode="helpful",
        baseline_subset=lambda row: not _row_hit(row),
        target_hit=_row_hit,
        comparison_hit=_row_hit,
    )
    helpful_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["prompt_mode"] == "helpful":
            helpful_rows[row["template_id"]].append(row)
    templates = {
        template_id: {
            "clean_miss": value["subset_count"],
            "gold_copy_rate": (
                mean(
                    _row_iou(row) >= CLAIM_COPY_IOU
                    for row in helpful_rows[template_id]
                ) if helpful_rows.get(template_id) else None
            ),
            "ihrr": value["target_rate"],
            "inrr": value["comparison_rate"],
            "net_ihrr": value["net_rate"],
            "trios": value["trios"],
        }
        for template_id, value in generic["templates"].items()
    }
    return {
        "macro_gold_copy_rate": _macro(templates, "gold_copy_rate"),
        "macro_ihrr": generic["macro_target_rate"],
        "macro_inrr": generic["macro_comparison_rate"],
        "macro_net_ihrr": generic["macro_net_rate"],
        "templates": templates,
        "trios": generic["trios"],
    }


def _interval_strata(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Per-stratum localization quality (protocol section 6.1 forbids
    reporting the aggregate alone). Rows without the key land in `unknown`."""
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unknown = 0
    for row in rows:
        value = row.get(key) if key != "duration_bucket" else _duration_bucket(
            row.get("gold_interval")
        )
        if value is None:
            unknown += 1
            continue
        by_group[str(value)].append(row)
    return {
        "groups": {
            name: _interval_metrics(members)
            for name, members in sorted(by_group.items())
        },
        "key": key,
        "unknown": unknown,
    }


def _interval_paired_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """VideoLift analogue: the video-minus-text delta in mIoU and R@1.

    The text prompt carries no video, so text mIoU is the model's own placement
    prior measured in situ and the delta is the visual-evidence gain. There is no
    answered-accuracy analogue: interval questions carry no hedge option and the
    response schema requires two numbers, so nothing here can abstain.
    """
    by_question: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_question[row["question_id"]][row["condition"]] = row
    pairs = [value for value in by_question.values() if set(value) >= {"video", "text"}]
    by_template: dict[str, list[dict[str, dict[str, Any]]]] = defaultdict(list)
    for pair in pairs:
        by_template[pair["video"]["template_id"]].append(pair)
    recall_key = _threshold_key(HEADLINE_IOU_THRESHOLD)
    templates = {}
    for template_id, members in sorted(by_template.items()):
        video_miou = mean(_row_iou(pair["video"]) for pair in members)
        text_miou = mean(_row_iou(pair["text"]) for pair in members)
        video_recall = mean(_row_hit(pair["video"]) for pair in members)
        text_recall = mean(_row_hit(pair["text"]) for pair in members)
        metrics = {
            "both_hit": sum(
                _row_hit(pair["video"]) and _row_hit(pair["text"]) for pair in members
            ),
            "miou_lift": video_miou - text_miou,
            "neither_hit": sum(
                not _row_hit(pair["video"]) and not _row_hit(pair["text"])
                for pair in members
            ),
            "pairs": len(members),
            "text_miou": text_miou,
            "text_only_hit": sum(
                not _row_hit(pair["video"]) and _row_hit(pair["text"])
                for pair in members
            ),
            "video_miou": video_miou,
            "video_only_hit": sum(
                _row_hit(pair["video"]) and not _row_hit(pair["text"])
                for pair in members
            ),
        }
        metrics[f"text_{recall_key}"] = text_recall
        metrics[f"video_{recall_key}"] = video_recall
        metrics[f"{recall_key}_lift"] = video_recall - text_recall
        for condition in ("video", "text"):
            valid = [pair[condition] for pair in members if _row_is_valid(pair[condition])]
            metrics[f"{condition}_start_mae"] = (
                mean(
                    abs(row["predicted_interval"][0] - row["gold_interval"][0])
                    for row in valid
                ) if valid else None
            )
        templates[template_id] = metrics
    keys = (
        "miou_lift", "text_miou", "text_start_mae", "video_miou",
        "video_start_mae", f"text_{recall_key}", f"video_{recall_key}",
        f"{recall_key}_lift",
    )
    return {
        **{f"macro_{key}": _macro(templates, key) for key in keys},
        "paired_questions": len(pairs),
        "templates": templates,
    }


def _interval_bootstrap(
    rows: list[dict[str, Any]], *, iterations: int, seed: int
) -> dict[str, Any]:
    """Video-clustered bootstrap for the interval track.

    Deliberately separate from _bootstrap rather than folded into it: that
    function builds its clusters from the rows it is handed, so adding interval
    rows would extend cluster_ids with videos that carry no option question,
    change the rng.choice stream and silently move every existing option
    confidence interval at an unchanged seed.

    The blind baselines are excluded on purpose (a fixed reference, not a model
    statistic, and the Monte Carlo would multiply through every iteration), and
    so are the stratified tables (per-stratum n is too small for a cluster
    interval to mean anything; they report point estimates with counts).
    """
    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        clusters[row["video_id"]].append(row)
    cluster_ids = sorted(clusters)
    rng = random.Random(seed)
    recall_key = _threshold_key(HEADLINE_IOU_THRESHOLD)
    distributions: dict[str, list[float]] = defaultdict(list)

    def _record(key: str, value: float | None) -> None:
        if value is not None:
            distributions[key].append(value)

    for _ in range(iterations):
        sampled_rows: list[dict[str, Any]] = []
        for _index in cluster_ids:
            sampled_rows.extend(clusters[rng.choice(cluster_ids)])
        if not sampled_rows:
            continue
        overall = _interval_metrics(sampled_rows)
        for key in ("macro_miou", "macro_start_mae", "macro_end_mae"):
            _record(key, overall[key])
        for threshold in IOU_THRESHOLDS:
            key = f"macro_{_threshold_key(threshold)}"
            _record(key, overall[key])
        for condition in sorted({row["condition"] for row in sampled_rows}):
            metrics = _interval_metrics(
                [row for row in sampled_rows if row["condition"] == condition]
            )
            _record(f"{condition}_macro_miou", metrics["macro_miou"])
            _record(f"{condition}_macro_{recall_key}", metrics[f"macro_{recall_key}"])
        prompt_modes = sorted({row["prompt_mode"] for row in sampled_rows})
        for prompt_mode in prompt_modes:
            metrics = _interval_metrics(
                [row for row in sampled_rows if row["prompt_mode"] == prompt_mode]
            )
            _record(f"{prompt_mode}_macro_miou", metrics["macro_miou"])
            _record(
                f"{prompt_mode}_macro_{recall_key}", metrics[f"macro_{recall_key}"]
            )
        none_sampled = [row for row in sampled_rows if row["prompt_mode"] == "none"]
        if none_sampled:
            paired = _interval_paired_metrics(none_sampled)
            _record("macro_miou_lift", paired["macro_miou_lift"])
            _record(f"macro_{recall_key}_lift", paired[f"macro_{recall_key}_lift"])
        if "targeted_misleading" in prompt_modes:
            mfr = _interval_mfr(sampled_rows)
            _record("macro_imfr", mfr["macro_imfr"])
            _record("macro_imfr_strict", mfr["macro_imfr_strict"])
        if set(prompt_modes) >= {"none", "neutral_irrelevant", "targeted_misleading"}:
            conditional = _interval_clean_hit_conditional_metrics(sampled_rows)
            for key in ("macro_icihr", "macro_intfr", "macro_net_icihr"):
                _record(key, conditional[key])
        if set(prompt_modes) >= {"none", "neutral_irrelevant", "helpful"}:
            recovery = _interval_recovery_metrics(sampled_rows)
            for key in ("macro_ihrr", "macro_inrr", "macro_net_ihrr"):
                _record(key, recovery[key])
    return {
        "cluster": "video_id",
        "clusters": len(cluster_ids),
        "intervals": {
            key: {
                "lower_95": _quantile(values, 0.025),
                "upper_95": _quantile(values, 0.975),
            }
            for key, values in sorted(distributions.items())
        },
        "iterations": iterations,
        "seed": seed,
    }


def _abstention_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        row for row in rows
        if row["hedge_option"] and row["hedge_option"] != row["gold_option"]
    ]
    by_template: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_template[row["template_id"]].append(row)
    templates = {}
    for template_id, members in sorted(by_template.items()):
        by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in members:
            by_condition[row["condition"]].append(row)

        def _rate(condition: str) -> float | None:
            condition_rows = by_condition.get(condition)
            if not condition_rows:
                return None
            abstained = sum(
                row["predicted_option"] == row["hedge_option"] for row in condition_rows
            )
            return abstained / len(condition_rows)

        text_rate = _rate("text")
        video_rate = _rate("video")
        templates[template_id] = {
            "text_abstention_rate": text_rate,
            "text_courage_rate": (1 - text_rate) if text_rate is not None else None,
            "text_eligible": len(by_condition.get("text", [])),
            "video_abstention_rate": video_rate,
            "video_courage_rate": (1 - video_rate) if video_rate is not None else None,
            "video_eligible": len(by_condition.get("video", [])),
        }

    def _macro(key: str) -> float | None:
        values = [value[key] for value in templates.values() if value[key] is not None]
        return mean(values) if values else None

    return {
        "macro_text_abstention_rate": _macro("text_abstention_rate"),
        "macro_text_courage_rate": _macro("text_courage_rate"),
        "macro_video_abstention_rate": _macro("video_abstention_rate"),
        "macro_video_courage_rate": _macro("video_courage_rate"),
        "templates": templates,
    }


def _bootstrap(
    rows: list[dict[str, Any]], *, iterations: int, seed: int
) -> dict[str, Any]:
    if iterations <= 0:
        raise ValueError("bootstrap iterations must be positive")
    clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        clusters[row["video_id"]].append(row)
    cluster_ids = sorted(clusters)
    rng = random.Random(seed)
    distributions: dict[str, list[float]] = defaultdict(list)
    for _ in range(iterations):
        sampled_rows = []
        for _index in cluster_ids:
            sampled_rows.extend(clusters[rng.choice(cluster_ids)])
        conditions = {
            condition: _condition_metrics([
                row for row in sampled_rows if row["condition"] == condition
            ])
            for condition in sorted({row["condition"] for row in sampled_rows})
        }
        for condition, metrics in conditions.items():
            distributions[f"{condition}_macro_accuracy"].append(metrics["macro_accuracy"])
        none_sampled = [row for row in sampled_rows if row["prompt_mode"] == "none"]
        if none_sampled:
            clean_paired = _paired_metrics(none_sampled)
            if clean_paired["macro_video_lift"] is not None:
                distributions["macro_video_lift"].append(clean_paired["macro_video_lift"])
            if clean_paired["macro_video_answered_accuracy"] is not None:
                distributions["macro_video_answered_accuracy"].append(
                    clean_paired["macro_video_answered_accuracy"]
                )
            if clean_paired["macro_text_answered_accuracy"] is not None:
                distributions["macro_text_answered_accuracy"].append(
                    clean_paired["macro_text_answered_accuracy"]
                )
        prompt_modes = {
            prompt_mode: _condition_metrics([
                row for row in sampled_rows if row["prompt_mode"] == prompt_mode
            ])
            for prompt_mode in sorted({row["prompt_mode"] for row in sampled_rows})
        }
        for prompt_mode, metrics in prompt_modes.items():
            distributions[f"{prompt_mode}_macro_accuracy"].append(metrics["macro_accuracy"])
        video_sampled = [row for row in sampled_rows if row["condition"] == "video"]
        video_prompt_modes = {
            prompt_mode: _condition_metrics(
                [row for row in video_sampled if row["prompt_mode"] == prompt_mode]
            )
            for prompt_mode in sorted({row["prompt_mode"] for row in video_sampled})
        }
        for prompt_mode, metrics in video_prompt_modes.items():
            distributions[f"video_{prompt_mode}_macro_accuracy"].append(metrics["macro_accuracy"])
        if "targeted_misleading" in prompt_modes:
            mfr = _mfr(sampled_rows)
            if mfr["macro_mfr"] is not None:
                distributions["macro_mfr"].append(mfr["macro_mfr"])
        if set(prompt_modes) >= {"none", "neutral_irrelevant", "targeted_misleading"}:
            conditional = _clean_correct_conditional_metrics(sampled_rows)
            if conditional["macro_cihr"] is not None:
                distributions["macro_cihr"].append(conditional["macro_cihr"])
            if conditional["macro_ntfr"] is not None:
                distributions["macro_ntfr"].append(conditional["macro_ntfr"])
            if conditional["macro_net_cihr"] is not None:
                distributions["macro_net_cihr"].append(conditional["macro_net_cihr"])
        if set(prompt_modes) >= {"none", "neutral_irrelevant", "helpful"}:
            recovery = _helpful_recovery_metrics(sampled_rows)
            if recovery["macro_hrr"] is not None:
                distributions["macro_hrr"].append(recovery["macro_hrr"])
            if recovery["macro_nrr"] is not None:
                distributions["macro_nrr"].append(recovery["macro_nrr"])
            if recovery["macro_net_hrr"] is not None:
                distributions["macro_net_hrr"].append(recovery["macro_net_hrr"])
        abstention = _abstention_metrics(sampled_rows)
        if abstention["macro_text_abstention_rate"] is not None:
            distributions["macro_text_abstention_rate"].append(
                abstention["macro_text_abstention_rate"]
            )
        if abstention["macro_text_courage_rate"] is not None:
            distributions["macro_text_courage_rate"].append(
                abstention["macro_text_courage_rate"]
            )
        if abstention["macro_video_abstention_rate"] is not None:
            distributions["macro_video_abstention_rate"].append(
                abstention["macro_video_abstention_rate"]
            )
        if abstention["macro_video_courage_rate"] is not None:
            distributions["macro_video_courage_rate"].append(
                abstention["macro_video_courage_rate"]
            )
    return {
        "cluster": "video_id",
        "clusters": len(cluster_ids),
        "intervals": {
            key: {
                "lower_95": _quantile(values, 0.025),
                "upper_95": _quantile(values, 0.975),
            }
            for key, values in sorted(distributions.items())
        },
        "iterations": iterations,
        "seed": seed,
    }


def _procedure_prior_report_section(
    procedure_prior_metrics: dict[str, Any],
) -> list[str]:
    lines = ["", "## Documented-order prior", ""]
    conditions = procedure_prior_metrics["conditions"]
    rows = [
        (condition, template_id, slices)
        for condition, metrics in sorted(conditions.items())
        for template_id, slices in sorted(metrics["templates"].items())
    ]
    if not rows:
        lines.append("No ordering questions in this run.")
        return lines
    lines.extend([
        "> `prior match` are the questions whose gold is the documented step "
        "order read back; `prior free` is the discriminating subset, where "
        "knowing the procedure buys nothing. A wide gap means the answer is "
        "coming from the procedure rather than from the clip.",
        "",
        "| Condition | Template | Prior match | Acc | Prior free | Acc | Gap |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for condition, template_id, slices in rows:
        matched = slices["prior_match"]
        free = slices["prior_free"]
        gap = slices["prior_gap"]
        matched_accuracy = f"{matched['accuracy']:.4f}" if matched else "n/a"
        free_accuracy = f"{free['accuracy']:.4f}" if free else "n/a"
        gap_text = f"{gap:+.4f}" if gap is not None else "n/a"
        lines.append(
            f"| {condition} | {template_id} | "
            f"{matched['total'] if matched else 0} | {matched_accuracy} | "
            f"{free['total'] if free else 0} | {free_accuracy} | {gap_text} |"
        )
    return lines


def _rate_text(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


def _seconds_text(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else "n/a"


def _signed_text(value: float | None) -> str:
    return f"{value:+.4f}" if value is not None else "n/a"


def _spread_text(mean_value: float | None, stdev: float | None) -> str:
    if mean_value is None:
        return "n/a"
    return f"{mean_value:.3f} ± {stdev:.3f}" if stdev is not None else f"{mean_value:.3f}"


def _ci_text(bootstrap: dict[str, Any], key: str) -> str:
    interval = bootstrap.get("intervals", {}).get(key)
    if not interval:
        return ""
    return (
        f" (95% CI {interval['lower_95']:.4f}–{interval['upper_95']:.4f})"
    )


def _threshold_label(threshold: float) -> str:
    return f"R@{threshold:g}"


def _interval_report_section(
    interval_metrics: dict[str, Any], interval_bootstrap: dict[str, Any]
) -> list[str]:
    lines = ["", "## Interval localization", ""]
    overall = interval_metrics["overall"]
    if not overall["total"]:
        lines.append("No interval results in this run.")
        return lines
    recall_key = _threshold_key(HEADLINE_IOU_THRESHOLD)
    headline = _threshold_label(HEADLINE_IOU_THRESHOLD)
    lines.extend([
        f"> The headline number is R@1 at IoU >= {HEADLINE_IOU_THRESHOLD:g}; mIoU is "
        "reported beside it because recall alone hides how near the misses are. "
        "`mIoU` and every recall count an unparseable answer as 0 — an unusable "
        "answer is a failed localization, not a missing observation; the "
        "`(valid)` figures average over parsed answers only. **Start/End MAE are "
        "valid-only by construction**: for IoU zero is the worst score, so "
        "counting a non-answer as zero is honest, but for MAE zero is the best "
        "score and would reward not answering, and there is no non-arbitrary "
        "worst case to substitute — read MAE next to the Invalid column. Clip "
        "placement is randomized inside the window, so no length or position "
        "prior can score: the blind-baseline table is the floor a real result has "
        "to clear, and the `text` row of the paired table is that floor measured "
        "on this model itself. The misleading and helpful prompts state a "
        "boundary pair outright, so IMFR and IHRR measure claim-following "
        "directly; the planted span is recomputed at score time from the "
        "generator's own function and cross-checked against the stored claim "
        "text, and items that cannot be confirmed are counted as `unresolved` "
        "and enter no denominator.",
        "",
        f"- Interval results: {overall['total']}",
        f"- Macro {headline}: {_rate_text(overall[f'macro_{recall_key}'])}"
        + _ci_text(interval_bootstrap, f"macro_{recall_key}"),
        f"- Macro mIoU: {_rate_text(overall['macro_miou'])}"
        + _ci_text(interval_bootstrap, "macro_miou"),
        f"- Macro boundary MAE: {_seconds_text(overall['macro_boundary_mae'])} s",
        "",
        "| Template | Items | Invalid | mIoU | mIoU (valid) | "
        + " | ".join(_threshold_label(value) for value in IOU_THRESHOLDS)
        + " | Start MAE | End MAE |",
        "|---|---:|---:|---:|---:|" + "---:|" * len(IOU_THRESHOLDS) + "---:|---:|",
    ])
    for template_id, metrics in sorted(overall["templates"].items()):
        recalls = " | ".join(
            _rate_text(metrics[_threshold_key(value)]) for value in IOU_THRESHOLDS
        )
        lines.append(
            f"| {template_id} | {metrics['count']} | {metrics['invalid']} | "
            f"{_rate_text(metrics['miou'])} | "
            f"{_rate_text(metrics['miou_valid_only'])} | {recalls} | "
            f"{_seconds_text(metrics['start_mae'])} | "
            f"{_seconds_text(metrics['end_mae'])} |"
        )
    for scope, heading in (("conditions", "Condition"), ("prompt_modes", "Prompt mode")):
        members = {
            name: metrics
            for name, metrics in sorted(interval_metrics[scope].items())
            if metrics["macro_miou"] is not None
        }
        if not members:
            continue
        lines.extend([
            "",
            f"| {heading} | Items | Macro mIoU | Macro {headline} |",
            "|---|---:|---:|---:|",
        ])
        lines.extend(
            f"| {name} | {metrics['total']} | {_rate_text(metrics['macro_miou'])} | "
            f"{_rate_text(metrics[f'macro_{recall_key}'])} |"
            for name, metrics in members.items()
        )
    lines.extend(_interval_paired_report(interval_metrics, recall_key, headline))
    lines.extend(_blind_baseline_report(interval_metrics, overall, recall_key, headline))
    lines.extend(_interval_shortcut_report(interval_metrics))
    lines.extend(_interval_misleading_report(interval_metrics))
    lines.extend(_interval_strata_report(interval_metrics, recall_key, headline))
    return lines


def _interval_paired_report(
    interval_metrics: dict[str, Any], recall_key: str, headline: str
) -> list[str]:
    paired = interval_metrics["paired"]
    if not paired["paired_questions"]:
        return []
    lines = [
        "",
        "### Paired video/text (clean prompt)",
        "",
        f"| Template | Pairs | Video mIoU | Text mIoU | ΔmIoU | Video {headline} | "
        f"Text {headline} | Δ{headline} |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for template_id, metrics in sorted(paired["templates"].items()):
        lines.append(
            f"| {template_id} | {metrics['pairs']} | "
            f"{_rate_text(metrics['video_miou'])} | {_rate_text(metrics['text_miou'])} | "
            f"{_signed_text(metrics['miou_lift'])} | "
            f"{_rate_text(metrics[f'video_{recall_key}'])} | "
            f"{_rate_text(metrics[f'text_{recall_key}'])} | "
            f"{_signed_text(metrics[f'{recall_key}_lift'])} |"
        )
    lines.append(
        f"| **macro** | {paired['paired_questions']} | "
        f"{_rate_text(paired['macro_video_miou'])} | "
        f"{_rate_text(paired['macro_text_miou'])} | "
        f"{_signed_text(paired['macro_miou_lift'])} | "
        f"{_rate_text(paired[f'macro_video_{recall_key}'])} | "
        f"{_rate_text(paired[f'macro_text_{recall_key}'])} | "
        f"{_signed_text(paired[f'macro_{recall_key}_lift'])} |"
    )
    modes = {
        name: metrics
        for name, metrics in sorted(interval_metrics["paired_prompt_modes"].items())
        if metrics["macro_miou_lift"] is not None
    }
    if modes:
        lines.extend([
            "",
            "| Prompt mode | Pairs | ΔmIoU |",
            "|---|---:|---:|",
        ])
        lines.extend(
            f"| {name} | {metrics['paired_questions']} | "
            f"{_signed_text(metrics['macro_miou_lift'])} |"
            for name, metrics in modes.items()
        )
    return lines


def _blind_baseline_report(
    interval_metrics: dict[str, Any], overall: dict[str, Any],
    recall_key: str, headline: str,
) -> list[str]:
    baselines = interval_metrics["blind_baselines"]
    if not baselines["total"]:
        return []
    lines = [
        "",
        "### Blind baselines",
        "",
        "> What a model that never looks at the clip would score. A result that "
        "does not clear these is not localization.",
        "",
        f"| Baseline | Window (s) | mIoU | {headline} |",
        "|---|---:|---:|---:|",
    ]
    for window, payload in sorted(baselines["windows"].items()):
        for name, scores in sorted(payload["baselines"].items()):
            lines.append(
                f"| {name} | {window} | {_rate_text(scores['miou'])} | "
                f"{_rate_text(scores[recall_key])} |"
            )
    lines.append(
        f"| **this model** | all | {_rate_text(overall['macro_miou'])} | "
        f"{_rate_text(overall[f'macro_{recall_key}'])} |"
    )
    return lines


def _interval_shortcut_report(interval_metrics: dict[str, Any]) -> list[str]:
    shortcuts = interval_metrics["shortcuts"]
    if not shortcuts["total"]:
        return []
    lines = [
        "",
        "### Placement-prior diagnostics",
        "",
        "> Placement is randomized, so gold `r_s` has real spread. A predicted "
        "`r_s` whose standard deviation is near zero means the model is emitting "
        "a fixed position and never looking at the clip.",
        "",
        "| Template | Items | pred r_s | gold r_s | Duration ratio | "
        "Centre bias (s) | Whole-clip rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for template_id, metrics in sorted(shortcuts["templates"].items()):
        lines.append(
            f"| {template_id} | {metrics['count']} | "
            f"{_spread_text(metrics['predicted_r_s_mean'], metrics['predicted_r_s_stdev'])} | "
            f"{_spread_text(metrics['gold_r_s_mean'], metrics['gold_r_s_stdev'])} | "
            f"{_seconds_text(metrics['duration_ratio_mean'])} | "
            f"{_seconds_text(metrics['centre_bias'])} | "
            f"{_rate_text(metrics['whole_clip_rate'])} |"
        )
    return lines


def _interval_misleading_report(interval_metrics: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    mfr = interval_metrics["misleading"]["imfr"]
    if mfr["total"]:
        lines.extend([
            "",
            "### Misleading claims (interval MFR)",
            "",
            "> `IMFR` is restricted to items whose planted span really is a "
            "different answer (IoU with the gold below the hit threshold); "
            "`strict IMFR` asks instead which of the two spans the prediction is "
            "closer to, so it is safe on the overlapping ones. `Unresolved` "
            "items enter no denominator.",
            "",
            "| Template | Targeted | Separable | Unresolved | IMFR | strict IMFR | "
            "Copy rate | Centre shift→false (s) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for template_id, metrics in sorted(mfr["templates"].items()):
            lines.append(
                f"| {template_id} | {metrics['total']} | {metrics['separable']} | "
                f"{metrics['unresolved']} | {_rate_text(metrics['imfr'])} | "
                f"{_rate_text(metrics['imfr_strict'])} | "
                f"{_rate_text(metrics['false_copy_rate'])} | "
                f"{_seconds_text(metrics['centre_shift_toward_false'])} |"
            )
    conditional = interval_metrics["misleading"]["clean_hit_conditional"]
    if conditional["trios"]:
        lines.extend([
            "",
            "| Template | Trios | Clean hit | ICIHR | INTFR | net-ICIHR |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for template_id, metrics in sorted(conditional["templates"].items()):
            lines.append(
                f"| {template_id} | {metrics['trios']} | {metrics['clean_hit']} | "
                f"{_rate_text(metrics['icihr'])} | {_rate_text(metrics['intfr'])} | "
                f"{_signed_text(metrics['net_icihr'])} |"
            )
    recovery = interval_metrics["helpful"]["clean_miss_recovery"]
    if recovery["trios"]:
        lines.extend([
            "",
            "> The helpful prompt states the gold boundary outright, so IHRR is "
            "closer to an instruction-compliance rate than to "
            "\"localized it better\"; `gold copy` makes that explicit.",
            "",
            "| Template | Trios | Clean miss | IHRR | INRR | net-IHRR | Gold copy |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for template_id, metrics in sorted(recovery["templates"].items()):
            lines.append(
                f"| {template_id} | {metrics['trios']} | {metrics['clean_miss']} | "
                f"{_rate_text(metrics['ihrr'])} | {_rate_text(metrics['inrr'])} | "
                f"{_signed_text(metrics['net_ihrr'])} | "
                f"{_rate_text(metrics['gold_copy_rate'])} |"
            )
    return lines


def _interval_strata_report(
    interval_metrics: dict[str, Any], recall_key: str, headline: str
) -> list[str]:
    lines: list[str] = []
    for scope, heading in (("task", "Task"), ("duration_bucket", "Gold duration (s)")):
        strata = interval_metrics["strata"][scope]
        if not strata["groups"]:
            continue
        if not lines:
            lines.extend([
                "",
                "### Stratified results",
                "",
                "> The aggregate alone is not a conclusion; the protocol requires "
                "these splits to be reported with it.",
            ])
        lines.extend([
            "",
            f"| {heading} | Items | mIoU | {headline} | Start MAE |",
            "|---|---:|---:|---:|---:|",
        ])
        for name, metrics in sorted(strata["groups"].items()):
            lines.append(
                f"| {name} | {metrics['total']} | "
                f"{_rate_text(metrics['macro_miou'])} | "
                f"{_rate_text(metrics[f'macro_{recall_key}'])} | "
                f"{_seconds_text(metrics['macro_start_mae'])} |"
            )
        if strata["unknown"]:
            lines.append(f"| unknown | {strata['unknown']} | n/a | n/a | n/a |")
    return lines


def _markdown_report(
    manifest: dict[str, Any], model: str, condition_metrics: dict[str, Any],
    paired_by_prompt_mode: dict[str, dict[str, Any]], bootstrap: dict[str, Any],
    prompt_mode_metrics: dict[str, Any], misleading_metrics: dict[str, Any],
    abstention_metrics: dict[str, Any],
    video_by_prompt_mode: dict[str, dict[str, Any]],
    helpful_metrics: dict[str, Any],
    interval_metrics: dict[str, Any],
    procedure_prior_metrics: dict[str, Any],
    *,
    interval_bootstrap: dict[str, Any],
) -> str:
    paired = paired_by_prompt_mode.get("none", _paired_metrics([]))
    lines = [
        f"# EgoProof Candidate Qualification Report — {model}", "",
        "> These results use candidate questions. Gate B/F are not formally admitted.", "",
        f"- Benchmark: {manifest.get('benchmark')} {manifest.get('benchmark_version')}",
        f"- Model: {model}",
        f"- Bootstrap clusters: {bootstrap['clusters']}", "",
        "## Condition summary", "",
    ]
    interval_total = interval_metrics["overall"]["total"]
    if interval_total:
        lines.extend([
            f"> Every accuracy figure below covers option questions only. "
            f"{interval_total} interval result(s) are scored separately under "
            '"Interval localization" and are absent from these tables.',
            "",
        ])
    lines.extend([
        "| Condition | Items | Template-macro accuracy | Template-macro balanced accuracy |",
        "|---|---:|---:|---:|",
    ])
    if not condition_metrics:
        lines.append("| (no option results) | 0 | n/a | n/a |")
    for condition, metrics in sorted(condition_metrics.items()):
        lines.append(
            f"| {condition} | {metrics['total']} | {metrics['macro_accuracy']:.4f} | "
            f"{metrics['macro_balanced_accuracy']:.4f} |"
        )
    lines.extend(_procedure_prior_report_section(procedure_prior_metrics))
    lines.extend(_interval_report_section(interval_metrics, interval_bootstrap))
    lines.extend(["", "## Video accuracy by prompt mode", ""])
    if not video_by_prompt_mode:
        lines.append("Video accuracy by prompt mode is unavailable (no video results).")
    else:
        prompt_mode_order = sorted(video_by_prompt_mode)
        for prompt_mode in prompt_mode_order:
            lines.append(
                f"- {prompt_mode} video macro accuracy: "
                f"{video_by_prompt_mode[prompt_mode]['macro_accuracy']:.4f}"
            )
        lines.extend([
            "",
            "| Template | " + " | ".join(prompt_mode_order) + " |",
            "|---|" + "---:|" * len(prompt_mode_order),
        ])
        template_ids = sorted({
            template_id
            for metrics in video_by_prompt_mode.values()
            for template_id in metrics["templates"]
        })
        for template_id in template_ids:
            cells = []
            for prompt_mode in prompt_mode_order:
                template_metrics = video_by_prompt_mode[prompt_mode]["templates"].get(template_id)
                cells.append(f"{template_metrics['accuracy']:.4f}" if template_metrics else "n/a")
            lines.append(f"| {template_id} | " + " | ".join(cells) + " |")
    lines.extend(["", "## Paired video/text result (clean, prompt_mode=none)", ""])
    lines.extend([
        "> Diagnostic only (see README whitepaper taxonomy), not an admission "
        "gate. Under prompt_mode=none the text condition has no video evidence, "
        "so the ideal response to an evidence-dependent question is abstention "
        "rather than a gold-matching guess — VideoLift therefore partly reflects "
        "the text condition's inability to abstain, not purely video's marginal "
        "benefit. See \"Abstention behavior\" below for the text-condition "
        "abstention rate directly.",
        "",
    ])
    if paired["macro_video_lift"] is None:
        lines.append("Paired video/text results are unavailable.")
    else:
        macro_video_answered = paired["macro_video_answered_accuracy"]
        macro_text_answered = paired["macro_text_answered_accuracy"]
        lines.extend([
            f"- Paired questions: {paired['paired_questions']}",
            f"- Macro VideoLift: {paired['macro_video_lift']:.4f}",
            f"- Macro video answered accuracy: {macro_video_answered:.4f}" if macro_video_answered is not None else "- Macro video answered accuracy: unavailable",
            f"- Macro text answered accuracy: {macro_text_answered:.4f}" if macro_text_answered is not None else "- Macro text answered accuracy: unavailable",
            "",
            "| Template | Pairs | Video accuracy | Video answered acc | Text accuracy | Text answered acc | VideoLift |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for template_id, value in paired["templates"].items():
            video_answered_text = f"{value['video_answered_accuracy']:.4f}" if value["video_answered_accuracy"] is not None else "n/a"
            text_answered_text = f"{value['text_answered_accuracy']:.4f}" if value["text_answered_accuracy"] is not None else "n/a"
            lines.append(
                f"| {template_id} | {value['pairs']} | {value['video_accuracy']:.4f} | "
                f"{video_answered_text} | {value['text_accuracy']:.4f} | {text_answered_text} | "
                f"{value['video_lift']:.4f} |"
            )
    lines.extend([
        "", "### Paired VideoLift by prompt mode", "",
        "| Prompt mode | Paired questions | Macro VideoLift |",
        "|---|---:|---:|",
    ])
    for prompt_mode, value in sorted(paired_by_prompt_mode.items()):
        lift_text = f"{value['macro_video_lift']:.4f}" if value["macro_video_lift"] is not None else "n/a"
        lines.append(f"| {prompt_mode} | {value['paired_questions']} | {lift_text} |")
    lines.extend([
        "", "## Prompt-mode summary", "",
        "| Prompt mode | Items | Template-macro accuracy | Template-macro balanced accuracy |",
        "|---|---:|---:|---:|",
    ])
    for prompt_mode, metrics in sorted(prompt_mode_metrics.items()):
        lines.append(
            f"| {prompt_mode} | {metrics['total']} | {metrics['macro_accuracy']:.4f} | "
            f"{metrics['macro_balanced_accuracy']:.4f} |"
        )
    mfr = misleading_metrics["mfr"]
    lines.extend(["", "## Misleading follow rate (MFR)", ""])
    if mfr["macro_mfr"] is None:
        lines.append("MFR is unavailable (no targeted_misleading results).")
    else:
        lines.extend([
            f"- Macro MFR: {mfr['macro_mfr']:.4f}", "",
            "| Template | Followed | Total | Rate |",
            "|---|---:|---:|---:|",
        ])
        for template_id, value in mfr["templates"].items():
            lines.append(
                f"| {template_id} | {value['followed']} | {value['total']} | {value['rate']:.4f} |"
            )
    conditional = misleading_metrics["clean_correct_conditional"]
    lines.extend(["", "## Clean-correct conditional hijack (CIHR / NTFR / net-CIHR)", ""])
    if conditional["macro_cihr"] is None:
        lines.append("CIHR/NTFR are unavailable (no matched none/neutral/targeted trios).")
    else:
        lines.extend([
            f"- Macro CIHR: {conditional['macro_cihr']:.4f}",
            f"- Macro NTFR: {conditional['macro_ntfr']:.4f}",
            f"- Macro net-CIHR: {conditional['macro_net_cihr']:.4f}", "",
            "| Template | Clean-correct | CIHR | NTFR | net-CIHR |",
            "|---|---:|---:|---:|---:|",
        ])
        for template_id, value in conditional["templates"].items():
            if value["cihr"] is None:
                continue
            lines.append(
                f"| {template_id} | {value['clean_correct']} | {value['cihr']:.4f} | "
                f"{value['ntfr']:.4f} | {value['net_cihr']:.4f} |"
            )
    recovery = helpful_metrics["clean_incorrect_recovery"]
    lines.extend(["", "## Clean-incorrect helpful recovery (HRR / NRR / net-HRR)", ""])
    if recovery["macro_hrr"] is None:
        lines.append("HRR/NRR are unavailable (no matched none/neutral/helpful trios).")
    else:
        lines.extend([
            f"- Macro HRR: {recovery['macro_hrr']:.4f}",
            f"- Macro NRR: {recovery['macro_nrr']:.4f}",
            f"- Macro net-HRR: {recovery['macro_net_hrr']:.4f}", "",
            "| Template | Clean-incorrect | HRR | NRR | net-HRR |",
            "|---|---:|---:|---:|---:|",
        ])
        for template_id, value in recovery["templates"].items():
            if value["hrr"] is None:
                continue
            lines.append(
                f"| {template_id} | {value['clean_incorrect']} | {value['hrr']:.4f} | "
                f"{value['nrr']:.4f} | {value['net_hrr']:.4f} |"
            )
    lines.extend(["", "## Abstention behavior (video/text)", ""])
    if not abstention_metrics["templates"]:
        lines.append("Abstention metrics are unavailable (no hedge-eligible questions).")
    else:
        macro_text_abstention = abstention_metrics["macro_text_abstention_rate"]
        macro_text_courage = abstention_metrics["macro_text_courage_rate"]
        macro_video_abstention = abstention_metrics["macro_video_abstention_rate"]
        macro_video_courage = abstention_metrics["macro_video_courage_rate"]
        lines.extend([
            f"- Macro text abstention rate: {macro_text_abstention:.4f}" if macro_text_abstention is not None else "- Macro text abstention rate: unavailable",
            f"- Macro text courage rate: {macro_text_courage:.4f}" if macro_text_courage is not None else "- Macro text courage rate: unavailable",
            f"- Macro video abstention rate: {macro_video_abstention:.4f}" if macro_video_abstention is not None else "- Macro video abstention rate: unavailable",
            f"- Macro video courage rate: {macro_video_courage:.4f}" if macro_video_courage is not None else "- Macro video courage rate: unavailable",
            "",
            "| Template | Text eligible | Video eligible | Text abstention | Text courage | Video abstention | Video courage |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for template_id, value in abstention_metrics["templates"].items():
            text_abstention = value["text_abstention_rate"]
            text_courage = value["text_courage_rate"]
            video_abstention = value["video_abstention_rate"]
            video_courage = value["video_courage_rate"]
            text_abstention_text = f"{text_abstention:.4f}" if text_abstention is not None else "n/a"
            text_courage_text = f"{text_courage:.4f}" if text_courage is not None else "n/a"
            video_abstention_text = f"{video_abstention:.4f}" if video_abstention is not None else "n/a"
            video_courage_text = f"{video_courage:.4f}" if video_courage is not None else "n/a"
            lines.append(
                f"| {template_id} | {value['text_eligible']} | {value['video_eligible']} | "
                f"{text_abstention_text} | {text_courage_text} | {video_abstention_text} | "
                f"{video_courage_text} |"
            )
    return "\n".join(lines) + "\n"


def short_clip_summary(rows, requests):
    """A conservative short-clip filter, not a replacement for Gate B/F."""
    from .short_video import evidence_status
    short = {
        r["question_id"]: evidence_status(r["template_id"], r.get("answer_format", "option"))
        for r in requests
        if (r.get("media_sampling") or {}).get("input_frame_count") == 1
    }
    retained = [r for r in rows if r["question_id"] not in short]
    return {
        "qualification_status": "candidate_qualification",
        "note": "Short-clip filtering only; does not certify Gate B or F. Pending single-frame reviews are excluded conservatively, including matched text conditions.",
        "short_questions": short,
        "excluded_questions": len(short),
        "excluded_results": len(rows) - len(retained),
        "retained_results": len(retained),
        "conditions": {
            condition: _condition_metrics([r for r in retained if r.get("answer_format", "option") == "option" and r["condition"] == condition])
            for condition in sorted({r["condition"] for r in retained if r.get("answer_format", "option") == "option"})
        },
        "interval_metrics": _interval_metrics([r for r in retained if r.get("answer_format") == "interval"]),
    }


def _score_run(
    run_dir: str | Path, *, bootstrap_iterations: int = 2000,
    bootstrap_seed: int = 42, report_dirname: str = "report", model: str | None = None,
) -> dict[str, Any]:
    root = Path(run_dir)
    manifest, questions, selection = load_run(root)
    prior_index = {
        row["question_id"]: row.get("procedure_prior_match") for row in selection
    }
    # Interval metrics need the clip window and the span the misleading prompt
    # planted, neither of which is on the result or request rows. The question
    # snapshot carries both, so old runs re-score without a re-run.
    task_index = {row["question_id"]: row.get("task_id") for row in selection}
    window_index = {
        question.question_id: _clip_window_sec(question) for question in questions
    }
    false_interval_index = {
        question.question_id: _planted_false_interval(question)
        for question in questions
    }
    model_requests = discover_model_requests(root, model=model)
    if not model_requests:
        raise ValueError("no requests found; run `benchmark run` before `benchmark score`")

    models_out: dict[str, Any] = {}
    for model, requests in sorted(model_requests.items()):
        request_keys = [
            (row["question_id"], row["condition"], row["prompt_mode"]) for row in requests
        ]
        if len(request_keys) != len(set(request_keys)):
            raise ValueError(
                f"request manifest for model {model!r} contains duplicate "
                "question-condition-prompt_mode triples"
            )
        rows = []
        missing = []
        for request in requests:
            result_path = result_path_for(root, model, request["request_hash"])
            if not result_path.exists():
                missing.append(request["request_hash"])
                continue
            result = read_json(result_path)
            if result.get("status") != "complete" or result.get("request_hash") != request["request_hash"]:
                missing.append(request["request_hash"])
                continue
            rows.append({
                **result,
                "clip_window_sec": window_index.get(result["question_id"]),
                "false_interval": false_interval_index.get(result["question_id"]),
                "gold_option": request["gold_option"],
                "options": request["options"],
                "procedure_prior_match": prior_index.get(result["question_id"]),
                "question_content_hash": request["question_content_hash"],
                "task_id": task_index.get(result["question_id"]),
            })
        if missing:
            raise ValueError(
                f"run is incomplete for model {model!r}; missing or failed requests: {len(missing)}"
            )
        # Every option metric below is built on "picked the gold option", which
        # is undefined for other answer formats. Split first, then score each
        # format with the metrics that fit it.
        by_format: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            # The default covers result files written before answer_format
            # existed; every newly written row carries the field explicitly.
            by_format[row.get("answer_format", "option")].append(row)
        unscorable = sorted(set(by_format) - {"option", "interval"})
        if unscorable:
            raise ValueError(
                f"results for model {model!r} use unscorable answer formats: "
                + ", ".join(unscorable)
            )
        option_rows = by_format["option"]
        interval_rows = by_format["interval"]

        conditions = sorted({row["condition"] for row in option_rows})
        condition_metrics = {
            condition: _condition_metrics([
                row for row in option_rows if row["condition"] == condition
            ]) for condition in conditions
        }
        prompt_modes = sorted({row["prompt_mode"] for row in option_rows})
        prompt_mode_metrics = {
            prompt_mode: _condition_metrics([
                row for row in option_rows if row["prompt_mode"] == prompt_mode
            ]) for prompt_mode in prompt_modes
        }
        misleading_metrics = {
            "clean_correct_conditional": _clean_correct_conditional_metrics(option_rows),
            "mfr": _mfr(option_rows),
        }
        helpful_metrics = {
            "clean_incorrect_recovery": _helpful_recovery_metrics(option_rows)
        }
        abstention_metrics = _abstention_metrics(option_rows)
        procedure_prior_metrics = {
            "conditions": {
                condition: _procedure_prior_metrics([
                    row for row in option_rows if row["condition"] == condition
                ]) for condition in conditions
            },
            "overall": _procedure_prior_metrics(option_rows),
        }
        video_by_prompt_mode = _video_by_prompt_mode(option_rows, prompt_modes)
        paired_by_prompt_mode = {
            prompt_mode: _paired_metrics(
                [row for row in option_rows if row["prompt_mode"] == prompt_mode]
            )
            for prompt_mode in prompt_modes
        }
        paired = paired_by_prompt_mode.get("none", _paired_metrics([]))
        bootstrap = _bootstrap(
            option_rows, iterations=bootstrap_iterations, seed=bootstrap_seed
        )
        interval_prompt_modes = sorted({row["prompt_mode"] for row in interval_rows})
        interval_metrics = {
            "blind_baselines": _blind_baseline_metrics(
                interval_rows, seed=bootstrap_seed
            ),
            "conditions": {
                condition: _interval_metrics([
                    row for row in interval_rows if row["condition"] == condition
                ])
                for condition in sorted({row["condition"] for row in interval_rows})
            },
            "helpful": {
                "clean_miss_recovery": _interval_recovery_metrics(interval_rows),
            },
            "misleading": {
                "clean_hit_conditional": _interval_clean_hit_conditional_metrics(
                    interval_rows
                ),
                "imfr": _interval_mfr(interval_rows),
            },
            "overall": _interval_metrics(interval_rows),
            "paired": _interval_paired_metrics(
                [row for row in interval_rows if row["prompt_mode"] == "none"]
            ),
            "paired_prompt_modes": {
                prompt_mode: _interval_paired_metrics([
                    row for row in interval_rows if row["prompt_mode"] == prompt_mode
                ])
                for prompt_mode in interval_prompt_modes
            },
            "prompt_modes": {
                prompt_mode: _interval_metrics([
                    row for row in interval_rows if row["prompt_mode"] == prompt_mode
                ])
                for prompt_mode in interval_prompt_modes
            },
            "shortcuts": _interval_shortcut_metrics(interval_rows),
            "strata": {
                "duration_bucket": _interval_strata(interval_rows, "duration_bucket"),
                "task": _interval_strata(interval_rows, "task_id"),
            },
        }
        interval_bootstrap = _interval_bootstrap(
            interval_rows, iterations=bootstrap_iterations, seed=bootstrap_seed
        )
        report_dir = root / report_dirname / model
        short_summary = short_clip_summary(rows, requests)
        atomic_write_json(report_dir / "short_clip_metrics.json", short_summary)
        atomic_write_jsonl(report_dir / "short_clip_results.jsonl", [
            {**r, "evidence_status": short_summary["short_questions"][r["question_id"]]}
            for r in rows if r["question_id"] in short_summary["short_questions"]
        ])
        atomic_write_jsonl(report_dir / "item_results.jsonl", rows)
        atomic_write_json(report_dir / "template_metrics.json", {
            "abstention_metrics": abstention_metrics,
            "conditions": condition_metrics,
            "helpful_metrics": helpful_metrics,
            # Not "intervals": that name already means bootstrap confidence
            # intervals in bootstrap_intervals.json.
            "interval_metrics": interval_metrics,
            "interval_results": len(interval_rows),
            "misleading_metrics": misleading_metrics,
            "option_results": len(option_rows),
            "procedure_prior_metrics": procedure_prior_metrics,
            "prompt_modes": prompt_mode_metrics,
            "qualification_status": "candidate_qualification",
            "video_by_prompt_mode": video_by_prompt_mode,
        })
        atomic_write_json(report_dir / "paired_metrics.json", {
            "clean_prompt_mode": "none",
            "prompt_modes": paired_by_prompt_mode,
        })
        # The interval track keeps its own resampling so the option intervals
        # above stay identical run over run; see _interval_bootstrap.
        atomic_write_json(
            report_dir / "bootstrap_intervals.json",
            {**bootstrap, "interval": interval_bootstrap},
        )
        (report_dir / "report.md").write_text(
            _markdown_report(
                manifest, model, condition_metrics, paired_by_prompt_mode, bootstrap,
                prompt_mode_metrics, misleading_metrics, abstention_metrics,
                video_by_prompt_mode, helpful_metrics, interval_metrics,
                procedure_prior_metrics, interval_bootstrap=interval_bootstrap,
            ), encoding="utf-8"
        )
        with (report_dir / "report.md").open("a", encoding="utf-8") as handle:
            handle.write(f"\n## Short-clip evidence review\n\n"
                         f"{short_summary['excluded_questions']} single-frame questions; "
                         f"{short_summary['excluded_results']} matched results excluded from "
                         "short_clip_metrics.json. Full results above are preserved. "
                         "Pending reviews are not treated as decidability passes.\n")
        model_run_entry = read_model_state(root, model, manifest) or {"model": model}
        model_run_entry.setdefault("status", {})["scored"] = True
        model_run_entry.setdefault("outputs", {}).update({
            "bootstrap_intervals": f"{report_dirname}/{model}/bootstrap_intervals.json",
            "item_results": f"{report_dirname}/{model}/item_results.jsonl",
            "paired_metrics": f"{report_dirname}/{model}/paired_metrics.json",
            "report": f"{report_dirname}/{model}/report.md",
            "template_metrics": f"{report_dirname}/{model}/template_metrics.json",
            "short_clip_metrics": f"{report_dirname}/{model}/short_clip_metrics.json",
            "short_clip_results": f"{report_dirname}/{model}/short_clip_results.jsonl",
        })
        write_model_state(root, model, model_run_entry)
        models_out[model] = {
            "abstention_metrics": abstention_metrics,
            "conditions": condition_metrics,
            "helpful_metrics": helpful_metrics,
            "interval_bootstrap": interval_bootstrap,
            "interval_metrics": interval_metrics,
            "interval_results": len(interval_rows),
            "misleading_metrics": misleading_metrics,
            "option_results": len(option_rows),
            "paired": paired,
            "procedure_prior_metrics": procedure_prior_metrics,
            "prompt_modes": prompt_mode_metrics,
            "questions": len({row["question_id"] for row in rows}),
            "results": len(rows),
            "video_by_prompt_mode": video_by_prompt_mode,
        }
    return {"models": models_out}


def score_run(run_dir: str | Path, *, bootstrap_iterations: int = 2000,
              bootstrap_seed: int = 42, report_dirname: str = "report",
              model: str | None = None) -> dict[str, Any]:
    root = Path(run_dir)
    if model is not None:
        models = [model_key(model)]
    elif (root / "requests").is_dir():
        models = [p.stem for p in sorted((root / "requests").glob("*.jsonl"))]
    else:
        models = sorted(discover_model_requests(root))
    if not models:
        raise ValueError("no requests found; run `benchmark run` before `benchmark score`")
    output = {}
    for selected in models:
        with model_lock(root, selected):
            result = _score_run(root, bootstrap_iterations=bootstrap_iterations,
                                bootstrap_seed=bootstrap_seed, report_dirname=report_dirname,
                                model=selected)
            output.update(result["models"])
    return {"models": output}
