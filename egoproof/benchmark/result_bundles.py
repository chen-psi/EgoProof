"""Lossless ZIP storage for a scored population's per-request result files.

``<root>/results/<model>/raw/`` and ``.../probabilities/`` hold one JSON file per
request. After a population's answers and probability exports are written, the
two directories can be replaced by ``raw.zip`` and ``probabilities.zip``: each
member keeps its file name and exact bytes, and a manifest records every
member's SHA-256. ``ResultReader`` returns exactly what ``read_json`` returned
for the loose file; loose files, when present, always win.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import zipfile

MANIFEST = "__results_bundle_v1__.json"
SCHEMA = "process_hall.results_bundle.v1"
KINDS = ("raw", "probabilities")


def bundle_path(root: Path, model: str, kind: str) -> Path:
    return Path(root) / "results" / model / f"{kind}.zip"


def _decode(body: bytes):
    # Same decoding as egoproof.io.read_json (Path.read_text: UTF-8, universal newlines).
    return json.loads(io.TextIOWrapper(io.BytesIO(body), encoding="utf-8").read())


class ResultReader:
    """Per-request results of one kind; loose file first, then the verified bundle."""

    def __init__(self, root: Path, model: str, kind: str):
        self.directory = Path(root) / "results" / model / kind
        self.bundle = bundle_path(root, model, kind)
        self.archive, self.files = None, {}
        if self.bundle.is_file():
            self.archive = zipfile.ZipFile(self.bundle)
            manifest = json.loads(self.archive.read(MANIFEST))
            if manifest.get("schema") != SCHEMA or manifest.get("kind") != kind:
                raise ValueError(f"Unknown results bundle: {self.bundle}")
            self.files = manifest["files"]
            if set(self.archive.namelist()) != {*self.files, MANIFEST}:
                raise ValueError(f"Results bundle members differ from its manifest: {self.bundle}")

    def get(self, request_hash: str, default=None):
        """The stored JSON value; ``default`` only when no file or member exists."""
        name = f"{request_hash}.json"
        path = self.directory / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        if name not in self.files:
            return default
        body = self.archive.read(name)
        if hashlib.sha256(body).hexdigest() != self.files[name]:
            raise ValueError(f"Results bundle checksum mismatch: {self.bundle}:{name}")
        return _decode(body)

    def close(self):
        if self.archive is not None:
            self.archive.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def pack_results(root: Path, model: str) -> dict[str, int]:
    """Replace each loose results directory by one verified bundle; idempotent and crash-safe.

    The bundle is written and fully verified before the directory is removed. A directory
    left beside an existing bundle (interrupted removal) must match it byte for byte.
    """
    packed = {}
    for kind in KINDS:
        directory = Path(root) / "results" / model / kind
        destination = bundle_path(root, model, kind)
        if not directory.is_dir():
            packed[kind] = 0
            continue
        files = sorted(p for p in directory.iterdir())
        if any(not p.is_file() or p.is_symlink() or p.name == MANIFEST for p in files):
            raise ValueError(f"Unexpected entry in {directory}")
        if destination.exists():
            with ResultReader(root, model, kind) as reader:
                for p in files:
                    if reader.files.get(p.name) != hashlib.sha256(p.read_bytes()).hexdigest():
                        raise ValueError(f"Loose result differs from its bundle: {p}")
            shutil.rmtree(directory)
            packed[kind] = len(files)
            continue
        temporary = destination.with_name("." + destination.name + ".tmp")
        digests = {}
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for p in files:
                body = p.read_bytes()
                digests[p.name] = hashlib.sha256(body).hexdigest()
                archive.writestr(p.name, body)
            archive.writestr(MANIFEST, json.dumps({"schema": SCHEMA, "kind": kind, "files": digests},
                                                  sort_keys=True))
        with zipfile.ZipFile(temporary) as archive:
            manifest = json.loads(archive.read(MANIFEST))
            if set(archive.namelist()) != {*digests, MANIFEST} or manifest["files"] != digests or any(
                    hashlib.sha256(archive.read(n)).hexdigest() != d for n, d in digests.items()):
                raise ValueError(f"Results bundle failed verification: {temporary}")
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        shutil.rmtree(directory)
        packed[kind] = len(files)
    return packed
