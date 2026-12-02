"""Randomized clip placement for the temporal localization question type.

A clip whose bounds are a deterministic function of the annotated action
encodes the answer in its own geometry: constant padding pins the normalized
boundaries to one point, and ratio padding pins them to a narrow interval that
a length prior alone can predict. Placement here is therefore randomized inside
a fixed-length window, so the normalized boundaries vary across samples and the
action has to be located visually. See
``docs/temporal_localization_clip_protocol_README_ZH_v2.md`` sections 2 and 3.

The window is a single length for every sample rather than the protocol's six
tiers. Choosing the tier from the action length would leak the very quantity the
question asks for: the tier alone would tell the model the order of magnitude of
the answer, which is a shortcut around looking at the video.

Frame count therefore follows the window, at 144 frames for 72 seconds. The
2 fps materialize rate is the benchmark-wide parameter every question type
shares and is not traded away for this one; the protocol's uniform 48-frame
budget (section 4) does not apply here. Nothing in the pipeline imposes a
48-frame limit: the only media ceiling is the runner's 768-frame cap, and the
window-order templates already encode clips several times longer than this one.

Actions shorter than ``MIN_ACTION_FRAMES`` sampled frames are excluded. On the
0.5 s frame grid, the best grid-aligned prediction for a gold span of length d
scores at worst ``(d - 0.5) / d``, so a 1 s action caps out at IoU 0.5 and can
never reach R@0.7 however well it is located. The floor puts every admitted
sample above that ceiling for all three reported thresholds.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from egoproof.io import stable_id
from egoproof.models import EventRecord


LOCALIZATION_WINDOW_SEC = 72.0
MIN_CONTEXT_SEC = 1.5
SAMPLING_FPS = 2.0
# Placement freedom is L - d - 2m, so the longest actions a window can hold would
# be pinned near the centre and lose the randomization this whole module exists
# for. Reserving a fixed fraction of the window keeps the normalized start free
# to move over at least that fraction, whatever the window length is.
PLACEMENT_FREEDOM_RATIO = 0.125
MAX_ACTION_SEC = (
    LOCALIZATION_WINDOW_SEC * (1 - PLACEMENT_FREEDOM_RATIO) - 2 * MIN_CONTEXT_SEC
)
# Six frames, the shortest gold span whose grid-aligned ceiling clears R@0.7.
MIN_ACTION_FRAMES = 6
MIN_ACTION_SEC = MIN_ACTION_FRAMES / SAMPLING_FPS
TARGET_FRAMES = int(LOCALIZATION_WINDOW_SEC * SAMPLING_FPS)
LOCALIZATION_CLIP_POLICY = "egooops_localization_clip_v2"

EXCLUDED_ACTION_TOO_SHORT = "action_below_frame_floor"
EXCLUDED_ACTION_TOO_LONG = "action_exceeds_window"
EXCLUDED_WINDOW_INFEASIBLE = "window_infeasible"
EXCLUDED_MISSING_MEDIA_DURATION = "missing_media_duration"
EXCLUDED_ANNOTATION_OVERRUN = "annotation_exceeds_media_duration"


@dataclass(frozen=True)
class LocalizationClip:
    """One randomized placement of an action inside the fixed window."""

    span: list[float]
    gold_interval: list[float]
    left_offset_sec: float
    r_s: float
    r_e: float
    window_sec: float
    sampling_fps: float


def clip_frame_timestamps(
    window_sec: float = LOCALIZATION_WINDOW_SEC,
    *,
    fps: float = SAMPLING_FPS,
) -> list[float]:
    """Clip-relative timestamps of the frames ffmpeg's fps filter emits."""
    if window_sec <= 0 or fps <= 0:
        raise ValueError("window and frame rate must be positive")
    count = int(window_sec * fps + 1e-9)
    return [round(index / fps, 3) for index in range(count)]


def is_eligible(duration_sec: float) -> bool:
    return MIN_ACTION_SEC <= duration_sec <= MAX_ACTION_SEC


def placement_rng(video_id: str, event_id: str) -> random.Random:
    """Per-sample generator, so a rebuild reproduces the very same clip."""
    return random.Random(stable_id("localization_clip", video_id, event_id))


def build_localization_clip_span(
    event: EventRecord,
    media_duration: float | None,
    *,
    rng: random.Random,
    window_sec: float = LOCALIZATION_WINDOW_SEC,
    min_context_sec: float = MIN_CONTEXT_SEC,
) -> tuple[LocalizationClip | None, str]:
    """Place ``event`` at a uniformly random offset inside the window.

    Returns ``(clip, "")`` on success and ``(None, reason)`` when the sample
    cannot be placed. The feasible left offsets form one interval, so sampling
    it directly is equivalent to rejection-sampling placements against the
    video bounds, and stays deterministic.
    """
    duration = event.end_sec - event.start_sec
    if duration < MIN_ACTION_SEC:
        return None, EXCLUDED_ACTION_TOO_SHORT
    if not is_eligible(duration):
        return None, EXCLUDED_ACTION_TOO_LONG
    if (
        not isinstance(media_duration, (int, float))
        or isinstance(media_duration, bool)
        or media_duration <= 0
    ):
        return None, EXCLUDED_MISSING_MEDIA_DURATION

    if event.end_sec > float(media_duration):
        # Shared taxonomy: the annotation itself runs past the source video, so
        # this is not a placement failure. The generator reports the same reason
        # for templates that do emit a seed for such an event.
        return None, EXCLUDED_ANNOTATION_OVERRUN

    lowest = max(min_context_sec, event.start_sec + window_sec - float(media_duration))
    highest = min(window_sec - duration - min_context_sec, event.start_sec)
    if lowest > highest:
        return None, EXCLUDED_WINDOW_INFEASIBLE

    left_offset = rng.uniform(lowest, highest)
    clip_start = round(event.start_sec - left_offset, 6)
    clip_end = round(clip_start + window_sec, 6)
    gold_start = round(event.start_sec - clip_start, 6)
    gold_end = round(event.end_sec - clip_start, 6)
    return LocalizationClip(
        span=[clip_start, clip_end],
        gold_interval=[gold_start, gold_end],
        left_offset_sec=round(left_offset, 6),
        r_s=round(gold_start / window_sec, 6),
        r_e=round(gold_end / window_sec, 6),
        window_sec=window_sec,
        sampling_fps=TARGET_FRAMES / window_sec,
    ), ""


def boundary_claim(step_label: str, interval: list[float]) -> str:
    """Natural-language statement of a clip-relative action boundary."""
    return (
        f'In this clip the step "{step_label}" runs from '
        f"{interval[0]:.1f} to {interval[1]:.1f} seconds."
    )


def misleading_interval(
    gold_interval: list[float],
    *,
    window_sec: float = LOCALIZATION_WINDOW_SEC,
) -> list[float]:
    """A wrong boundary pair for the targeted-misleading prompt condition.

    Shifted whole toward whichever side of the clip has more room, by enough to
    leave the true interval where the room allows, so the claim contradicts the
    visual evidence rather than merely blurring it.
    """
    start, end = gold_interval
    duration = end - start
    room_left = start
    room_right = window_sec - end
    shift = min(duration + 1.0, max(room_left, room_right))
    if room_right >= room_left:
        moved = [start + shift, end + shift]
    else:
        moved = [start - shift, end - shift]
    return [round(min(max(value, 0.0), window_sec), 6) for value in moved]


def clip_metadata(clip: LocalizationClip) -> dict[str, Any]:
    """Auditable record of how one clip was placed."""
    return {
        "clip_policy": LOCALIZATION_CLIP_POLICY,
        "gold_interval": list(clip.gold_interval),
        "left_offset_sec": clip.left_offset_sec,
        "r_e": clip.r_e,
        "r_s": clip.r_s,
        "sampling_fps": clip.sampling_fps,
        "window_sec": clip.window_sec,
    }
