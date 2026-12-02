"""Enabled only in the environment of the probe's vLLM launcher."""
import os

if os.environ.get("BENCHMARK_VIDEO_PROBE_DIR"):
    # Python normally swallows sitecustomize exceptions. Fail closed instead:
    # an enabled but broken probe must not silently leave a server unobserved.
    try:
        from egoproof.benchmark.vllm_probe import install

        install()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(78)
