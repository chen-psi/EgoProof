#!/usr/bin/env python3
"""Finalize a rendered HoloAssist v0.2 package with decoded-pixel hashes.

This migration helper is used only for an already rendered preflight produced
while the stricter decoded-pixel invariant was added. Fresh builds should use
build_holoassist_content_review_v0_2.py directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import build_holoassist_content_review_v0_2 as builder


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=builder.OUTPUT)
    parser.add_argument("--zip-path", type=Path, default=builder.ZIP_PATH)
    parser.add_argument("--ffmpeg", type=str)
    args = parser.parse_args()
    preflight = args.preflight_dir.resolve()
    output = args.output.resolve()
    zip_path = args.zip_path.resolve()
    external_checksum = zip_path.with_suffix(".zip.sha256")
    if not preflight.is_dir():
        raise FileNotFoundError(preflight)
    if output.exists() or zip_path.exists() or external_checksum.exists():
        raise FileExistsError("final output, ZIP or checksum already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(preflight), str(output))

    for name in sorted(builder.TEMPLATE_FILES):
        shutil.copy2(builder.UI_TEMPLATE / name, output / name)
    ffmpeg, _, _ = builder.locate_ffmpeg(args.ffmpeg)
    media_rows = builder.read_jsonl(
        output / "RENDERED_MEDIA_MANIFEST.jsonl"
    )
    for row in media_rows:
        path = output / row["rendered_media_relpath"]
        row["decoded_pixel_sha256"] = builder.decoded_pixel_sha256(
            ffmpeg, path
        )
        row["decoded_pixel_format"] = "ordered yuv420p raw frames"
    builder.write_jsonl(
        output / "RENDERED_MEDIA_MANIFEST.jsonl", media_rows
    )

    pixel_by_chain = {
        row["chain_id"]: row["decoded_pixel_sha256"] for row in media_rows
    }
    catalog = builder.read_json(output / "REVIEW_CATALOG.json")
    for chain in catalog["chains"]:
        chain["media"]["decoded_pixel_sha256"] = pixel_by_chain[
            chain["chain_id"]
        ]
        chain["exact_input_sha256"] = builder.exact_input_sha(chain)
    content = {
        key: value for key, value in catalog.items() if key != "catalog_sha256"
    }
    catalog["catalog_sha256"] = builder.sha256_bytes(
        builder.canonical_json(content)
    )
    write_json(output / "REVIEW_CATALOG.json", catalog)
    (output / "review_catalog.js").write_text(
        "window.HOLOASSIST_CONTENT_REVIEW = "
        + builder.canonical_json(catalog).decode("utf-8")
        + ";\n",
        encoding="utf-8",
        newline="\n",
    )

    manifest = builder.read_json(output / "PACKAGE_MANIFEST.json")
    manifest["rendered_media"]["decoded_pixel_streams_hashed"] = len(
        media_rows
    )
    current_source_checksums = builder.parse_and_verify_checksums(
        builder.SOURCE_BUILD
    )
    manifest["source_stage_a"]["sha256sums_sha256"] = builder.sha256_file(
        builder.SOURCE_BUILD / "SHA256SUMS.txt"
    )
    manifest["source_stage_a"]["verified_file_count"] = len(
        current_source_checksums
    )
    manifest["tooling"]["builder_sha256"] = builder.sha256_file(
        Path(builder.__file__).resolve()
    )
    write_json(output / "PACKAGE_MANIFEST.json", manifest)
    (output / "README.md").write_text(
        builder.readme(
            ffmpeg_version=manifest["tooling"]["ffmpeg_version"],
            total_media_bytes=manifest["rendered_media"]["total_bytes"],
        ),
        encoding="utf-8",
        newline="\n",
    )
    builder.write_checksums(output)

    subprocess.run(
        [sys.executable, str(output / "verify_package.py")], check=True
    )
    subprocess.run(
        [
            sys.executable,
            str(output / "validate_submission.py"),
            "--self-test",
        ],
        check=True,
    )
    builder.create_zip(output, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC failed")
        if len(archive.namelist()) != len(set(archive.namelist())):
            raise ValueError("ZIP contains duplicate names")
    second = zip_path.with_name(f"{zip_path.name}.determinism.tmp")
    builder.create_zip(output, second)
    first_sha = builder.sha256_file(zip_path)
    second_sha = builder.sha256_file(second)
    second.unlink()
    if first_sha != second_sha:
        raise ValueError("deterministic ZIP rebuild differs")
    external_checksum.write_text(
        f"{first_sha}  {zip_path.name}\n",
        encoding="utf-8",
        newline="\n",
    )
    summary = {
        "output": output.as_posix(),
        "zip": zip_path.as_posix(),
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": first_sha,
        "chain_count": len(catalog["chains"]),
        "media_count": len(media_rows),
        "decoded_pixel_hash_count": len(pixel_by_chain),
        "gold_count": 0,
        "model_option_count": 0,
        "package_validation": "passed",
        "submission_self_test": "passed",
        "deterministic_zip": first_sha == second_sha,
        "zip_crc": True,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
