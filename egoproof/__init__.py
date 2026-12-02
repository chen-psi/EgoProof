"""Evidence-linked process-claim hallucination benchmark primitives."""

from egoproof.models import (
    DatasetCapabilities,
    DatasetManifest,
    DependencyTemplate,
    EventRecord,
    QuestionTemplateDefinition,
    QuestionRecord,
    ValidationError,
)
from egoproof.readable import render_candidates, render_events
from egoproof.templates import QuestionSeed, QuestionTemplate, TemplateContext

__all__ = [
    "DatasetCapabilities",
    "DatasetManifest",
    "DependencyTemplate",
    "EventRecord",
    "QuestionTemplateDefinition",
    "QuestionRecord",
    "QuestionSeed",
    "QuestionTemplate",
    "TemplateContext",
    "ValidationError",
    "render_candidates",
    "render_events",
]
