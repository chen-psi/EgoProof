"""Names and hooks shared by the inference-time mitigation strategies.

The baselines that ship with the benchmark (VERDICT, self-consistency, zero-shot CoT)
are wired into ``questions_release`` directly. Further strategies register here: each
gives the entry that goes into the request identity, an optional system prompt, and an
optional ``build`` step that runs once before the final answer and returns a dict with
``final_prompt``. A module named ``_extensions`` next to this one is imported if it
exists and may call :func:`register`.
"""

from __future__ import annotations

import importlib
from typing import Any, Callable

NONE = "none"

_REGISTERED: dict[str, dict[str, Any]] = {}


def split_answer_line(prompt: str) -> tuple[str, str]:
    """The adapted release prompt ends with its answer instruction."""
    head, sep, tail = prompt.rpartition("\n\n")
    if not sep:
        raise ValueError("unexpected release prompt layout")
    return head, tail


def register(name: str, *, identity: Callable[[], dict[str, Any] | None],
             system_prompt: str | None = None,
             build: Callable[[dict[str, Any], Any, dict[str, Any]], dict[str, Any]] | None = None) -> None:
    if name == NONE or name in _REGISTERED:
        raise ValueError(f"mitigation already defined: {name}")
    _REGISTERED[name] = {"identity": identity, "system_prompt": system_prompt, "build": build}


def names() -> tuple[str, ...]:
    """Registered strategies, in registration order."""
    return tuple(_REGISTERED)


def built_names() -> frozenset[str]:
    """Registered strategies that run a build step before the final answer."""
    return frozenset(name for name, spec in _REGISTERED.items() if spec["build"])


def identity(name: str) -> dict[str, Any] | None:
    """Request-identity entry; ``None`` keeps baseline hashes unchanged."""
    if name == NONE:
        return None
    if name not in _REGISTERED:
        raise ValueError(f"unknown mitigation: {name}")
    return _REGISTERED[name]["identity"]()


def system_prompt(name: str) -> str | None:
    return _REGISTERED.get(name, {}).get("system_prompt")


def build(request: dict[str, Any], llm_interface: Any, media_kwargs: dict[str, Any]) -> dict[str, Any]:
    return _REGISTERED[request["mitigation"]]["build"](request, llm_interface, media_kwargs)


def _load_extensions() -> None:
    module = f"{__package__}._extensions"
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise


_load_extensions()
