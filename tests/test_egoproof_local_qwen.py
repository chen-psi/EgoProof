import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from egoproof.benchmark.local_qwen import (
    ANSWER_RESPONSE_SCHEMA,
    LocalQwenInterface,
    normalize_image_paths,
    normalize_video_paths,
)


class _FakeCompletions:
    def __init__(self, *, finish_reason="stop", error=None):
        self.calls = []
        self.finish_reason = finish_reason
        self.error = error

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='{"answers":[]}'),
                finish_reason=self.finish_reason,
            )],
            usage=None,
        )


def _interface(completions):
    interface = LocalQwenInterface.__new__(LocalQwenInterface)
    interface.model = "qwen2.5-vl-7b"
    interface.base_url = "http://localhost:8001/v1"
    interface.client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return interface


class EgoProofLocalQwenTest(unittest.TestCase):
    def test_normalizes_single_and_multiple_media_paths(self):
        self.assertEqual(normalize_video_paths("video.mp4"), ["video.mp4"])
        self.assertEqual(normalize_image_paths(["a.jpg", None]), ["a.jpg"])

    def test_accepts_custom_strict_response_schema(self):
        completions = _FakeCompletions()
        custom = {"type": "object", "properties": {"option": {"type": "string"}}}

        _interface(completions).query(
            "system", "user", response_schema=custom,
            response_schema_name="process_hall_answer",
        )

        response_format = completions.calls[0]["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertEqual(response_format["json_schema"]["name"], "process_hall_answer")
        self.assertEqual(response_format["json_schema"]["schema"], custom)
        self.assertIs(response_format["json_schema"]["strict"], True)

    def test_uses_default_response_schema(self):
        completions = _FakeCompletions()
        _interface(completions).query("system", "user")
        schema = completions.calls[0]["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema, ANSWER_RESPONSE_SCHEMA)

    def test_attaches_existing_video_and_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            video = Path(temporary) / "clip.mp4"
            image = Path(temporary) / "frame.jpg"
            video.write_bytes(b"video")
            image.write_bytes(b"image")
            completions = _FakeCompletions()

            _interface(completions).query(
                "system", "user", video_paths=video, image_paths=[image],
                media_io_kwargs={
                    "video": {"fps": 2.0, "num_frames": 768}
                },
            )

            content = completions.calls[0]["messages"][1]["content"]
            self.assertEqual([item["type"] for item in content], [
                "text", "video_url", "image_url"
            ])
            self.assertEqual(content[1]["video_url"]["url"], video.resolve().as_uri())
            self.assertEqual(content[2]["image_url"]["url"], image.resolve().as_uri())
            self.assertEqual(
                completions.calls[0]["extra_body"],
                {
                    "media_io_kwargs": {
                        "video": {"fps": 2.0, "num_frames": 768}
                    }
                },
            )

    def test_text_request_does_not_send_video_sampling_kwargs(self):
        completions = _FakeCompletions()
        _interface(completions).query(
            "system", "user",
            media_io_kwargs={"video": {"fps": 2.0, "num_frames": 768}},
        )
        self.assertNotIn("extra_body", completions.calls[0])

    def test_missing_video_does_not_silently_become_text_only(self):
        from egoproof.benchmark.short_video import MediaInputError
        completions = _FakeCompletions()
        with self.assertRaises(MediaInputError):
            _interface(completions).query("system", "user", video_paths=["missing.mp4"])
        self.assertEqual(completions.calls, [])

    def test_raises_retryable_error_at_length_limit(self):
        completions = _FakeCompletions(finish_reason="length")
        with self.assertLogs(
            "egoproof.benchmark.local_qwen", level="ERROR"
        ):
            with self.assertRaisesRegex(
                RuntimeError, "maximum output-token limit was reached"
            ) as raised:
                _interface(completions).query("system", "user")
        self.assertEqual(raised.exception.partial_text, '{"answers":[]}')

    def test_propagates_provider_error_without_schema_retry(self):
        completions = _FakeCompletions(error=RuntimeError("schema rejected"))
        with self.assertLogs(
            "egoproof.benchmark.local_qwen", level="ERROR"
        ):
            with self.assertRaisesRegex(RuntimeError, "schema rejected"):
                _interface(completions).query("system", "user")
        self.assertEqual(len(completions.calls), 1)

    def test_logged_provider_error_is_truncated_but_raised_whole(self):
        message = "Failed to apply processor on data=" + "x" * 100_000
        completions = _FakeCompletions(error=RuntimeError(message))
        with self.assertLogs(
            "egoproof.benchmark.local_qwen", level="ERROR"
        ) as logs:
            with self.assertRaises(RuntimeError) as raised:
                _interface(completions).query("system", "user")
        self.assertLess(len(logs.output[0]), 3000)
        self.assertIn("[100034 chars]", logs.output[0])
        self.assertEqual(str(raised.exception), message)


if __name__ == "__main__":
    unittest.main()
