"""Public dataset question-template protocol.

Dataset-owned templates translate normalized events into logical question seeds.
Seeds deliberately contain no prompt condition or generated identifier; those are
added by the common generator.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from egoproof.models import DatasetCapabilities, DependencyTemplate, EventRecord


@dataclass(frozen=True)
class TemplateContext:
    """Read-only inputs made available to one dataset question template."""

    dataset: str
    video_id: str
    events: tuple[EventRecord, ...]
    capabilities: DatasetCapabilities
    dependency_index: Mapping[str, DependencyTemplate]
    rng: random.Random
    prompt_context: Mapping[str, Any] = field(default_factory=dict)
    media_duration_sec: Optional[float] = None
    omissions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def bundle_id(self) -> str:
        return f"{self.dataset}_{self.video_id}"


@dataclass(frozen=True)
class QuestionSeed:
    """A dataset-authored logical question before prompt-condition expansion."""

    template_id: str
    chain_layer: str
    chain_position: int
    family: str
    question: str
    options: Sequence[str]
    gold_answer: str
    event_ids: Sequence[str]
    evidence_ids: Sequence[str]
    reference_clip_spans: Mapping[str, Sequence[float]]
    dependency_template_id: str
    false_claim: str
    gold_claim: str
    false_answer: str
    perturbed_slot: str
    authoritative_spec: Mapping[str, Any] = field(
        default_factory=lambda: {"required": False, "source_id": None, "text": None}
    )
    dependency_eligible: bool = True
    distractor_required: bool = False
    answerability: str = "answerable"
    main_score: bool = True
    diagnostic_chain: bool = False
    hedge_option: Optional[str] = None
    # "interval" seeds answer a clip-relative [start, end] pair; they leave
    # options/gold_answer/false_answer empty and set gold_interval instead.
    answer_format: str = "option"
    gold_interval: Optional[Sequence[float]] = None


class QuestionTemplate(ABC):
    """Protocol implemented by dataset-owned question templates."""

    template_id: str

    def prepare(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        *,
        seed: int,
        media_durations: Mapping[str, float],
    ) -> None:
        """Prepare deterministic dataset-level generation decisions."""

    @abstractmethod
    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        ...
