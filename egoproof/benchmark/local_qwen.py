"""Local Qwen provider used by the EgoProof benchmark runner."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any


from .short_video import MediaInputError, decoded_frame_count, single_frame_url

logger = logging.getLogger(__name__)
LOGGED_ERROR_CHARS = 2000


class TruncatedResponseError(RuntimeError):
    """A length-limited response; ``partial_text`` keeps what was generated."""

    def __init__(self, partial_text: str, partial_reasoning: str | None = None):
        super().__init__(
            "Local Qwen response was truncated because the maximum "
            "output-token limit was reached"
        )
        self.partial_text = partial_text
        self.partial_reasoning = partial_reasoning


def message_reasoning(message: Any) -> str | None:
    """Reasoning text split off by vLLM's --reasoning-parser (None without one)."""
    for name in ("reasoning", "reasoning_content"):
        value = getattr(message, name, None)
        if value is None:
            value = (getattr(message, "model_extra", None) or {}).get(name)
        if value is not None:
            return value
    return None


ANSWER_RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["answers"],
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["question_id", "answer", "explanation"],
                "properties": {
                    "question_id": {"type": "integer"},
                    "answer": {"type": "string"},
                    "explanation": {"type": "string"},
                },
            },
        },
    },
}


def normalize_video_paths(video_paths: Any) -> list[str]:
    """Normalize one or more video paths to a list."""
    if not video_paths:
        return []
    if isinstance(video_paths, (str, os.PathLike)):
        return [str(video_paths)]
    return [str(path) for path in video_paths if path]


def normalize_image_paths(image_paths: Any) -> list[str]:
    """Normalize one or more image paths to a list."""
    if not image_paths:
        return []
    if isinstance(image_paths, (str, os.PathLike)):
        return [str(image_paths)]
    return [str(path) for path in image_paths if path]


class LocalQwenInterface:
    """Local Qwen 2.5 VL interface using a vLLM OpenAI-compatible API."""

    supports_video = True

    def __init__(
        self,
        api_key: str = "EMPTY",
        model: str = "qwen2.5-vl-7b",
        base_url: str = "http://localhost:8001/v1",
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "Please install the openai package: pip install openai"
            ) from exc

        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.client = OpenAI(api_key=api_key, base_url=self.base_url)

    @staticmethod
    def _path_to_file_url(path: str) -> str:
        """Convert a local media path to a file URL."""
        return Path(path).resolve().as_uri()

    def _video_to_file_url(self, video_path: str) -> str:
        """Retain the original provider's video URL helper."""
        return self._path_to_file_url(video_path)

    def _create_completion(
        self, messages: list[dict[str, Any]], kwargs: dict[str, Any],
        use_structured_answers: bool,
    ) -> Any:
        request_kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.0),
            "max_tokens": kwargs.get("max_tokens", 1024),
        }
        if kwargs.get("top_logprobs") is not None:
            request_kwargs["logprobs"] = True
            request_kwargs["top_logprobs"] = kwargs["top_logprobs"]
        media_io_kwargs = kwargs.get("media_io_kwargs")
        if media_io_kwargs:
            request_kwargs["extra_body"] = {
                "media_io_kwargs": media_io_kwargs,
            }
        if kwargs.get("return_token_ids"):
            request_kwargs.setdefault("extra_body", {})["return_token_ids"] = True
        if use_structured_answers:
            request_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": kwargs.get(
                        "response_schema_name", "benchmark_answers"
                    ),
                    "description": "Structured answers for benchmark questions.",
                    "schema": kwargs.get(
                        "response_schema", ANSWER_RESPONSE_SCHEMA
                    ),
                    "strict": True,
                },
            }
        return self.client.chat.completions.create(**request_kwargs)

    def _build_messages(self, system_prompt: str, user_prompt: str, kwargs: dict):
        video_paths = normalize_video_paths(kwargs.get("video_paths"))
        image_paths = normalize_image_paths(kwargs.get("image_paths"))
        # With labels, each video follows its own label and the prompt comes
        # last (the Questions release layout); otherwise the prompt leads.
        video_labels = kwargs.get("video_labels")
        if video_labels is not None and len(video_labels) != len(video_paths):
            raise ValueError("video_labels must match video_paths")
        user_content: list[dict[str, Any]] = (
            [] if video_labels is not None else [{"type": "text", "text": user_prompt}]
        )

        for index, video_path in enumerate(video_paths):
            if not os.path.exists(video_path):
                raise MediaInputError(f"Video file not found: {video_path}")
            audit = kwargs.get("media_sampling")
            url = self._path_to_file_url(video_path)
            if audit is not None:
                count = decoded_frame_count(video_path)
                if count == 0:
                    raise MediaInputError(f"Video has no decodable frames: {video_path}")
                if count != audit["input_frame_count"]:
                    raise MediaInputError(f"Decoded frame count disagrees with sidecar: {video_path}")
                if count == 1:
                    url = single_frame_url(video_path)
                    kwargs["media_io_kwargs"] = {"video": {
                        "num_frames": 2, "fps": audit["input_fps"],
                        "frames_indices": [0, 0], "total_num_frames": 2,
                        "duration": audit["short_video"]["output_duration_sec"],
                    }}
            if video_labels is not None:
                user_content.append({
                    "type": "text", "text": f"Video segment: {video_labels[index]}",
                })
            user_content.append({
                "type": "video_url",
                "video_url": {"url": url},
            })

        for image_path in image_paths:
            if not os.path.exists(image_path):
                logger.warning("Image file not found: %s", image_path)
                continue
            user_content.append({
                "type": "image_url",
                "image_url": {"url": self._path_to_file_url(image_path)},
            })

        if video_labels is not None:
            user_content.append({"type": "text", "text": user_prompt})
        messages = [{"role": "user", "content": user_content}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        logger.info("Local Qwen request media: image_url_count=%s video_url_count=%s",
                    len(image_paths), len(video_paths))
        completion_kwargs = dict(kwargs)
        if not any(
            item.get("type") == "video_url" for item in user_content
        ):
            completion_kwargs.pop("media_io_kwargs", None)

        return messages, completion_kwargs

    def _query_choice(self, system_prompt, user_prompt, kwargs):
        try:
            messages, completion_kwargs = self._build_messages(
                system_prompt, user_prompt, kwargs
            )

            response = self._create_completion(
                messages,
                completion_kwargs,
                kwargs.get("structured_answers", True),
            )
            choice = response.choices[0]
            finish_reason = getattr(choice, "finish_reason", None)
            logger.info("Local Qwen finish_reason: %s", finish_reason)
            logger.info("Local Qwen usage: %s", getattr(response, "usage", None))
            if finish_reason == "length":
                raise TruncatedResponseError(choice.message.content or "",
                                             message_reasoning(choice.message))
            return choice
        except Exception as exc:
            # vLLM processor errors can embed whole video tensors (gigabytes of log).
            message = str(exc)
            if len(message) > LOGGED_ERROR_CHARS:
                message = f"{message[:LOGGED_ERROR_CHARS]}... [{len(message)} chars]"
            logger.error("Local Qwen query failed: %s", message)
            raise

    def query(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> str:
        return self._query_choice(system_prompt, user_prompt, kwargs).message.content.strip()

    def query_with_logprobs(self, system_prompt, user_prompt, *, top_logprobs=20, **kwargs):
        """Generate as ``query`` and also return the per-token logprobs that
        the server reports for the generated tokens (after any constraint)."""
        choice = self._query_choice(
            system_prompt, user_prompt, {**kwargs, "top_logprobs": top_logprobs})
        content = choice.message.content
        tokens = [
            {"token": item.token, "logprob": float(item.logprob),
             "top_logprobs": [{"token": alt.token, "logprob": float(alt.logprob)}
                              for alt in (item.top_logprobs or [])]}
            for item in (getattr(choice.logprobs, "content", None) or [])
        ]
        return {"text": content.strip(),
                "leading_whitespace": len(content) - len(content.lstrip()),
                "tokens": tokens}

    def query_with_reasoning(self, system_prompt, user_prompt, **kwargs):
        """Generate with native thinking: the server's reasoning parser keeps the
        reasoning out of ``content``, and structured outputs apply only after it.
        ``token_ids`` are all generated tokens (reasoning, end marker, answer)."""
        choice = self._query_choice(
            system_prompt, user_prompt, {**kwargs, "return_token_ids": True})
        reasoning = message_reasoning(choice.message)
        if reasoning is None:
            raise ValueError("Server returned no reasoning; start vLLM with --reasoning-parser")
        return {"text": (choice.message.content or "").strip(), "reasoning": reasoning,
                "token_ids": list(getattr(choice, "token_ids", None) or [])}

    def probability_preflight(self):
        """Validate the serving protocol once, before concurrent scoring."""
        from .probability_provider import preflight
        return preflight(self)

    def score_option_prefix(self, system_prompt, user_prompt, prefix, labels, **kwargs):
        from .probability_provider import score_prefix
        messages, completion_kwargs = self._build_messages(system_prompt, user_prompt, kwargs)
        return score_prefix(self, messages, completion_kwargs, prefix, labels)
