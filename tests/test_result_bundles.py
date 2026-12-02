import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

from egoproof.benchmark.result_bundles import MANIFEST, ResultReader, bundle_path, pack_results
from egoproof.io import atomic_write_json, read_json

MODEL = "m"


class ResultBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "arm"
        self.values = {"a" * 64: {"label": "A", "text": "ü\nline"}, "b" * 64: None, "c" * 64: [1, 2.5, "x"]}
        for kind in ("raw", "probabilities"):
            for key, value in self.values.items():
                atomic_write_json(self.root / "results" / MODEL / kind / f"{key}.json", value)

    def loose(self, kind):
        return {k: read_json(self.root / "results" / MODEL / kind / f"{k}.json") for k in self.values}

    def test_packed_values_equal_read_json_and_missing_is_distinct_from_null(self):
        before = {kind: self.loose(kind) for kind in ("raw", "probabilities")}
        self.assertEqual(pack_results(self.root, MODEL), {"raw": 3, "probabilities": 3})
        for kind in ("raw", "probabilities"):
            self.assertFalse((self.root / "results" / MODEL / kind).exists())
            with ResultReader(self.root, MODEL, kind) as reader:
                self.assertEqual({k: reader.get(k) for k in self.values}, before[kind])
                sentinel = object()
                self.assertIsNone(reader.get("b" * 64, sentinel))
                self.assertIs(reader.get("d" * 64, sentinel), sentinel)

    def test_loose_file_wins_over_bundle(self):
        pack_results(self.root, MODEL)
        atomic_write_json(self.root / "results" / MODEL / "raw" / f"{'a' * 64}.json", {"label": "B"})
        with ResultReader(self.root, MODEL, "raw") as reader:
            self.assertEqual(reader.get("a" * 64), {"label": "B"})

    def test_reader_without_bundle_matches_original_loader(self):
        with ResultReader(self.root, MODEL, "raw") as reader:
            self.assertEqual({k: reader.get(k) for k in self.values}, self.loose("raw"))
            self.assertIsNone(reader.get("d" * 64))

    def test_tampered_member_is_rejected(self):
        pack_results(self.root, MODEL)
        path = bundle_path(self.root, MODEL, "raw")
        with zipfile.ZipFile(path) as archive:
            members = {n: archive.read(n) for n in archive.namelist()}
        members[f"{'a' * 64}.json"] = b'{"label": "Z"}'
        with zipfile.ZipFile(path, "w") as archive:
            for name, body in members.items():
                archive.writestr(name, body)
        with ResultReader(self.root, MODEL, "raw") as reader, self.assertRaisesRegex(ValueError, "checksum"):
            reader.get("a" * 64)

    def test_interrupted_removal_completes_and_changed_loose_file_is_refused(self):
        backup = Path(self.temporary.name) / "backup"
        shutil.copytree(self.root / "results" / MODEL / "raw", backup)
        pack_results(self.root, MODEL)
        shutil.copytree(backup, self.root / "results" / MODEL / "raw")  # removal did not happen
        self.assertEqual(pack_results(self.root, MODEL)["raw"], 3)
        self.assertFalse((self.root / "results" / MODEL / "raw").exists())
        shutil.copytree(backup, self.root / "results" / MODEL / "raw")
        atomic_write_json(self.root / "results" / MODEL / "raw" / f"{'a' * 64}.json", {"label": "C"})
        with self.assertRaisesRegex(ValueError, "differs from its bundle"):
            pack_results(self.root, MODEL)
        self.assertEqual(pack_results(Path(self.temporary.name) / "absent", MODEL), {"raw": 0, "probabilities": 0})

    def test_manifest_member_list_must_match(self):
        pack_results(self.root, MODEL)
        path = bundle_path(self.root, MODEL, "probabilities")
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("extra.json", "{}")
        with self.assertRaisesRegex(ValueError, "differ from its manifest"):
            ResultReader(self.root, MODEL, "probabilities")
        self.assertIn(MANIFEST, zipfile.ZipFile(bundle_path(self.root, MODEL, "raw")).namelist())


if __name__ == "__main__":
    unittest.main()
