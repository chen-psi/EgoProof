"""Independent model state and process-scoped advisory locks within one run."""
from contextlib import contextmanager
from functools import wraps
import fcntl
import inspect
from pathlib import Path

from egoproof.io import read_json, atomic_write_json


def model_key(model):
    if not isinstance(model, str) or not model or model in {'.', '..'} or '/' in model or '\\' in model:
        raise ValueError('model must be a nonempty filename-safe identifier')
    return model


def read_model_state(root, model, manifest=None):
    path = Path(root) / 'model_runs' / f'{model_key(model)}.json'
    if path.exists():
        return read_json(path)
    if manifest is None:
        manifest = read_json(Path(root) / 'run_manifest.json')
    if model in (manifest.get('model_runs') or {}):
        return manifest['model_runs'][model]
    legacy = manifest.get('model_run') or {}
    return legacy if legacy.get('model') == model else {}


def write_model_state(root, model, state):
    atomic_write_json(Path(root) / 'model_runs' / f'{model_key(model)}.json', state)


@contextmanager
def model_lock(root, model):
    path = Path(root) / '.locks' / f'{model_key(model)}.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Model {model!r} is already running or scoring in {root}') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def model_locked(function):
    signature = inspect.signature(function)
    @wraps(function)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        with model_lock(bound.arguments['run_dir'], bound.arguments['model']):
            return function(*args, **kwargs)
    return wrapped
