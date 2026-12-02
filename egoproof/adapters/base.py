"""Public dataset adapter protocol and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import importlib
import pkgutil
from typing import Any, Dict, Iterable, Mapping, Sequence, Type

from egoproof.models import (
    DatasetCapabilities,
    DependencyTemplate,
    EventRecord,
    QuestionTemplateDefinition,
)
from egoproof.templates import QuestionTemplate


class DatasetAdapter(ABC):
    name: str
    requires_prompt_context: bool = False

    @abstractmethod
    def capabilities(self) -> DatasetCapabilities:
        ...

    @abstractmethod
    def iter_events(self, source_dir: str | Path, split: str) -> Iterable[EventRecord]:
        ...

    @abstractmethod
    def question_templates(
        self,
        definitions: Sequence[QuestionTemplateDefinition] | None = None,
    ) -> Sequence[QuestionTemplate]:
        ...

    @abstractmethod
    def dependency_templates(self) -> Iterable[DependencyTemplate]:
        ...

    def audit_events(
        self,
        events: Sequence[EventRecord],
        source_dir: str | Path | None = None,
    ) -> dict | None:
        """Dataset-specific label-audit checks over emitted events.

        Returns ``{"errors": [...], "checks": {...}, "summary": {...}}`` or
        None when the adapter defines no audit. ``source_dir`` enables checks
        that need the raw dataset (for example media-duration probing).
        """
        return None

    def prompt_context(
        self,
        source_dir: str | Path,
        split: str,
    ) -> dict[str, Any] | None:
        """Return dataset-owned model-visible background, when required."""
        return None

    def validate_prompt_context(self, value: Mapping[str, Any]) -> None:
        """Validate a serialized dataset-owned prompt context."""
        return None


_REGISTRY: Dict[str, Type[DatasetAdapter]] = {}
_DISCOVERED = False


def register_adapter(adapter_cls: Type[DatasetAdapter]) -> Type[DatasetAdapter]:
    name = adapter_cls.name.strip().lower()
    if not name:
        raise ValueError("adapter name may not be empty")
    registered = _REGISTRY.get(name)
    if registered is not None and registered is not adapter_cls:
        raise ValueError(f"duplicate dataset adapter: {name}")
    _REGISTRY[name] = adapter_cls
    return adapter_cls


def _discover_adapters() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    import egoproof.adapters as adapters_package

    for module in pkgutil.iter_modules(adapters_package.__path__):
        if module.name == "base" or module.name.startswith("_"):
            continue
        importlib.import_module(f"{adapters_package.__name__}.{module.name}")
    _DISCOVERED = True


def get_adapter(name: str) -> DatasetAdapter:
    _discover_adapters()
    try:
        return _REGISTRY[name.lower()]()
    except KeyError as exc:
        raise KeyError(f"Unknown dataset adapter: {name}") from exc
