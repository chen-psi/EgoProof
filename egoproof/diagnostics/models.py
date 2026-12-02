"""Models the diagnostics can load. ``family`` names the adapter module under ``adapters/``."""
from __future__ import annotations

# The model name matches the name in the source run's requests.
MODELS = {'qwen3.6-27b': dict(layers=64, directory='Qwen3.6-27B', family='qwen3_5'),
          'glm-5.3-flash': dict(layers=45, directory='GLM-5.3-Flash', family='glm5_next'),
          'qwen3-vl-32b-thinking': dict(layers=64, directory='Qwen3-VL-32B-Thinking', family='qwen3_vl_t5')}


def _load_extensions():
    """Optional ``_extensions`` module: further MODELS, and subcommands for the CLI."""
    import importlib
    module=f'{__package__}._extensions'
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name!=module:
            raise
        return None


EXTENSIONS=_load_extensions()
if EXTENSIONS:
    MODELS.update(EXTENSIONS.MODELS)
