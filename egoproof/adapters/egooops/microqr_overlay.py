"""Render confirmed MicroQR observations on source videos, without making clips."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

from egoproof.benchmark.common import sha256_file
from egoproof.io import atomic_write_json, atomic_write_jsonl
from .microqr import MICROQR_SCHEMA_VERSION, discover_videos, grid_for_bbox

OVERLAY_POLICY_VERSION = "egooops_microqr_overlay_v1"
DEFAULT_FONT = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"


def run_command(command: list[str], **kwargs: Any) -> str:
    result = subprocess.run(command, capture_output=True, text=True, **kwargs)
    if result.returncode or (command[1:3] == ["-v", "error"] and result.stderr.strip()):
        raise RuntimeError(f"{command[0]} failed: {result.stderr[-8000:]}")
    return result.stdout


def probe_video(path: Path, ffprobe_bin: str, *, frames: bool = False) -> dict:
    command = [ffprobe_bin, "-v", "error", "-select_streams", "v:0",
               "-show_entries", "stream=width,height,start_time,duration,nb_frames,r_frame_rate,avg_frame_rate:stream_side_data",
               "-of", "json", str(path)]
    data = json.loads(run_command(command))["streams"][0]
    result = {"width": int(data["width"]), "height": int(data["height"]),
              "start_time": float(data.get("start_time", 0)),
              "duration": float(data["duration"]),
              "fps": float(Fraction(data["avg_frame_rate"])),
              "frame_count": int(data["nb_frames"])}
    if abs(result["start_time"]) > 1e-6:
        raise ValueError(f"nonzero source PTS requires an explicit scan/render mapping: {path}")
    if any(float(side.get("rotation", 0)) % 360 for side in data.get("side_data_list", [])):
        raise ValueError(f"rotated source requires explicit geometry mapping: {path}")
    if result["fps"] <= 0 or result["duration"] <= 0:
        raise ValueError(f"invalid video metadata: {path}")
    if frames:
        # Full decode: check the actual timeline, not only header frame counts.
        decoded = json.loads(run_command([
            ffprobe_bin, "-v", "error", "-threads", "1", "-select_streams", "v:0",
            "-show_frames", "-show_entries", "frame=best_effort_timestamp_time",
            "-of", "json", str(path)]))["frames"]
        pts = [float(frame["best_effort_timestamp_time"]) for frame in decoded]
        if len(pts) != result["frame_count"] or not pts:
            raise ValueError(f"decoded frame count mismatch: {path}")
        if any(abs(t - i / result["fps"]) > 0.0001 for i, t in enumerate(pts)):
            raise ValueError(f"nonuniform/offset source timeline: {path}")
        result["decoded_frame_count"] = len(pts)
        result["first_pts"] = pts[0]
        result["last_pts"] = pts[-1]
    return result


def load_observations(path: Path, *, fps: float, width: int, height: int) -> list[dict]:
    if fps != 2.0:
        raise ValueError("overlay v1 requires the audited 2 FPS scan policy")
    observations = []
    seen = set()
    for line in path.read_text().splitlines():
        track = json.loads(line)
        if track.get("schema_version") != MICROQR_SCHEMA_VERSION:
            raise ValueError("overlay requires v2 sightings with observation geometry")
        hits = track["observations"]
        if len(hits) != track["hit_count"] or not hits:
            raise ValueError("track hit_count disagrees with observations")
        if abs(hits[0]["t_sec"] - track["t_start"]) > 1e-6 or abs(hits[-1]["t_sec"] - track["t_end"]) > 1e-6:
            raise ValueError("track endpoints disagree with observations")
        previous = None
        for hit in hits:
            t = float(hit["t_sec"])
            marker = str(track["marker"])
            bbox = hit["bbox"]
            corners = hit["corners"]
            if not marker.isdigit() or int(marker) < 0 or not math.isfinite(t) or t < 0:
                raise ValueError("invalid marker/time")
            if len(corners) != 4 or any(len(p) != 2 for p in corners) or len(bbox) != 4:
                raise ValueError("missing observation geometry")
            if not all(math.isfinite(v) for v in [*bbox, *(v for p in corners for v in p)]):
                raise ValueError("nonfinite observation geometry")
            if abs(t - hit["frame_index"] / fps) > 1e-6:
                raise ValueError("observation is not on the scan time grid")
            if previous is not None and abs(t - previous - 1 / fps) > 1e-6:
                raise ValueError("non-contiguous observations in track")
            previous = t
            if grid_for_bbox(bbox, width=width, height=height) != track["grid"]:
                raise ValueError("observation grid mismatch")
            key = (t, marker)
            if key in seen:
                raise ValueError("duplicate marker observation")
            seen.add(key)
            observations.append({**hit, "marker": marker, "grid": track["grid"]})
    return sorted(observations, key=lambda h: (h["t_sec"], int(h["marker"])))


def overlaps(a: tuple, b: tuple) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def layout_badges(observations: list[dict], *, width: int, height: int,
                  duration: float, font_path: Path) -> tuple[list[dict], list[dict], int]:
    from PIL import ImageFont
    size = max(12, round(36 * min(width, height) / 720))
    font = ImageFont.truetype(str(font_path), size)
    border = max(2, round(size / 6))
    gap = border * 2
    groups = defaultdict(list)
    for hit in observations:
        groups[(hit["t_sec"], hit["grid"])].append(hit)
    badges, omitted = [], []
    for (t, grid), hits in sorted(groups.items()):
        if t >= duration:
            continue
        occupied = []
        for slot, hit in enumerate(sorted(hits, key=lambda h: int(h["marker"]))):
            if slot >= 3:
                omitted.append({"t_sec": t, "marker": hit["marker"], "grid": grid,
                                "reason": "grid_capacity"})
                continue
            text = f'Q{hit["marker"]}'
            bounds = font.getbbox(text)
            bw = math.ceil(font.getlength(text)) + 2 * border
            bh = bounds[3] - bounds[1] + 2 * border
            if bw > width or bh > height:
                raise ValueError("badge larger than video")
            left, top, right, bottom = hit["bbox"]
            cx, cy = (left + right) / 2, (top + bottom) / 2
            # Place outside the code along the dominant outward direction.
            if abs(cx / width - .5) >= abs(cy / height - .5):
                x = right + gap if cx >= width / 2 else left - gap - bw
                y = cy - bh / 2
            else:
                x = cx - bw / 2
                y = bottom + gap if cy >= height / 2 else top - gap - bh
            x = round(min(max(x, 0), width - bw))
            y = round(min(max(y, 0), height - bh))
            candidates = [y]
            for distance in range(1, math.ceil(height / (bh + gap)) + 1):
                candidates.extend((y + distance * (bh + gap), y - distance * (bh + gap)))
            placed = next((candidate for candidate in candidates
                           if 0 <= candidate <= height - bh
                           and not any(overlaps((x, candidate, bw, bh), r) for r in occupied)), None)
            if placed is None:
                omitted.append({"t_sec": t, "marker": hit["marker"], "grid": grid,
                                "reason": "no_vertical_space"})
                continue
            occupied.append((x, placed, bw, bh))
            grid_index = (int(grid[1]) - 1) * 3 + int(grid[3]) - 1
            badges.append({"start": t, "end": min(t + .5, duration),
                           "marker": hit["marker"], "grid": grid,
                           "slot": grid_index * 3 + slot, "x": x + border,
                           "y": placed + border, "box": [x, placed, bw, bh]})
    return badges, omitted, size


def filter_files(badges: list[dict], size: int) -> tuple[str, str]:
    """Bound filter count to 27; sendcmd changes text/position at observations.

    enable remains gte(t,start)*lt(t,end), including when no next hit exists.
    """
    commands = []
    slots = sorted({b["slot"] for b in badges})
    for b in sorted(badges, key=lambda b: (b["start"], b["slot"])):
        target = f'drawtext@badge{b["slot"]}'
        commands.append(
            f'{b["start"]:.9f} [enter] {target} reinit '
            f"'text=Q{b['marker']}:x={b['x']}:y={b['y']}', "
            f"[enter] {target} enable 'gte(t,{b['start']:.9f})*lt(t,{b['end']:.9f})';"
        )
    filters = ["sendcmd=f=commands.txt"] if commands else ["null"]
    for slot in slots:
        filters.append(
            f"drawtext@badge{slot}=fontfile=font.ttf:text='':fontsize={size}:"
            f"fontcolor=white:box=1:boxcolor=0xC0007F@0.65:boxborderw={max(2, round(size / 6))}:"
            "x=0:y=0:enable=0"
        )
    return ",\n".join(filters) + "\n", "\n".join(commands) + "\n"


def render_video(source: Path, sightings: Path, output: Path, *, task_id: str,
                 ffmpeg_bin: str, ffprobe_bin: str, font_path: Path,
                 threads: int = 2, overwrite: bool = False) -> dict:
    started = time.monotonic()
    manifest_path = output.with_suffix(".manifest.json")
    scan_manifest = json.loads(sightings.with_suffix(".manifest.json").read_text())
    source_hash, scan_hash = sha256_file(source), sha256_file(sightings)
    if (scan_manifest.get("status") != "completed"
            or scan_manifest["signature"]["source_sha256"] != source_hash
            or scan_manifest.get("jsonl_sha256") != scan_hash):
        raise ValueError("scan manifest does not match source/sightings")
    signature = {
        "policy_version": OVERLAY_POLICY_VERSION,
        "source_sha256": source_hash, "sightings_sha256": scan_hash,
        "scan_manifest_sha256": sha256_file(sightings.with_suffix(".manifest.json")),
        "font_sha256": sha256_file(font_path),
        "ffmpeg_version": run_command([ffmpeg_bin, "-version"]).splitlines()[0],
        "crf": 10, "preset": "slow", "pix_fmt": "yuv420p", "threads": threads,
        "hold_sec": .5, "color": "0xC0007F@0.65", "fontsize_at_720": 36,
        "max_badges_per_grid": 3,
    }
    if manifest_path.exists() and output.exists() and not overwrite:
        try:
            old = json.loads(manifest_path.read_text())
            if (old.get("signature") == signature and old.get("status") == "completed"
                    and old.get("output_sha256") == sha256_file(output)
                    and all(sha256_file(output.parent / name) == digest
                            for name, digest in old["audit_sha256"].items())):
                return {**old, "status": "skipped"}
        except (ValueError, OSError, KeyError):
            pass
    source_meta = probe_video(source, ffprobe_bin, frames=True)
    scan_meta = scan_manifest["result"]
    if (scan_meta["width"], scan_meta["height"]) != (source_meta["width"], source_meta["height"]):
        raise ValueError("scan/render coordinate dimensions differ")
    observations = load_observations(sightings, fps=scan_manifest["signature"]["fps"],
                                     width=source_meta["width"], height=source_meta["height"])
    badges, omitted, size = layout_badges(
        observations, width=source_meta["width"], height=source_meta["height"],
        duration=source_meta["duration"], font_path=font_path)
    filters, commands = filter_files(badges, size)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{source.stem}.", dir=output.parent) as temp:
        tempdir = Path(temp)
        (tempdir / "filter.txt").write_text(filters)
        (tempdir / "commands.txt").write_text(commands)
        shutil.copyfile(font_path, tempdir / "font.ttf")
        render_started = time.monotonic()
        run_command([
            ffmpeg_bin, "-v", "warning", "-y", "-threads", str(threads),
            "-i", str(source.resolve()), "-map", "0:v:0", "-an",
            "-filter_threads", "1", "-filter_script:v", "filter.txt",
            "-c:v", "libx264", "-threads", str(threads), "-crf", "10",
            "-preset", "slow", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
            "-movflags", "+faststart", "rendered.mp4"], cwd=tempdir)
        render_sec = time.monotonic() - render_started
        rendered = tempdir / "rendered.mp4"
        output_meta = probe_video(rendered, ffprobe_bin, frames=True)
        for field in ("width", "height", "frame_count", "first_pts", "last_pts"):
            if output_meta[field] != source_meta[field]:
                raise ValueError(f"render changed {field}: {source_meta[field]} -> {output_meta[field]}")
        if abs(output_meta["duration"] - source_meta["duration"]) > .001:
            raise ValueError("render changed video duration")
        output_hash = sha256_file(rendered)
        os.replace(rendered, output)
    badge_path = output.with_suffix(".badges.jsonl")
    omitted_path = output.with_suffix(".omitted.jsonl")
    atomic_write_jsonl(badge_path, badges)
    atomic_write_jsonl(omitted_path, omitted)
    # Persist exact executable filter artifacts for inspection/reproduction.
    filter_path = output.with_suffix(".filter.txt")
    command_path = output.with_suffix(".commands.txt")
    filter_path.write_text(filters)
    command_path.write_text(commands)
    result = {
        "status": "completed", "task_id": task_id, "video_id": source.stem,
        "source_path": str(source.resolve()), "sightings_path": str(sightings.resolve()),
        "output_path": str(output.resolve()), "signature": signature,
        "output_sha256": output_hash, "source_metadata": source_meta,
        "output_metadata": output_meta, "observations": len(observations),
        "rendered_observations": len(badges), "omitted_observations": len(omitted),
        "audit_sha256": {p.name: sha256_file(p) for p in
                         (badge_path, omitted_path, filter_path, command_path)},
        "render_sec": round(render_sec, 3), "elapsed_sec": round(time.monotonic() - started, 3),
    }
    atomic_write_json(manifest_path, result)
    return result


def run_microqr_overlay(source_dir: str | Path, *, sightings_dir: str | Path | None = None,
                        out_dir: str | Path | None = None, task: str | None = None,
                        video_id: str | None = None, workers: int = 1, threads: int = 2,
                        ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe",
                        font_path: str | Path = DEFAULT_FONT, dry_run: bool = False,
                        overwrite: bool = False, sample_per_task: bool = False,
                        exclude_video_ids: tuple[str, ...] = (),
                        report_path: str | Path | None = None) -> dict:
    source_dir = Path(source_dir)
    sightings_dir = Path(sightings_dir or source_dir / "derived/microqr_sightings_v2")
    out_dir = Path(out_dir or source_dir / "videos_qr_badge")
    if workers < 1 or threads < 1:
        raise ValueError("workers and threads must be positive")
    videos = discover_videos(source_dir, task=task, video_id=video_id)
    videos = [(task_id, path) for task_id, path in videos if path.stem not in exclude_video_ids]
    if sample_per_task:
        first = {}
        for task_id, path in videos:
            first.setdefault(task_id, path)
        videos = list(first.items())
    if not videos:
        raise ValueError("no videos matched")
    jobs = [(task_id, path, sightings_dir / f"{path.stem}.jsonl",
             out_dir / task_id / f"{path.stem}.mp4") for task_id, path in videos]
    if any(source.resolve() == output.resolve() for _, source, _, output in jobs):
        raise ValueError("overlay must not overwrite source videos")
    if dry_run:
        return {"dry_run": True, "videos": len(jobs), "jobs": [
            {"task_id": task_id, "source": str(source), "sightings": str(sightings),
             "output": str(output)} for task_id, source, sightings, output in jobs]}
    results = []
    report_path = Path(report_path) if report_path is not None else out_dir / "report.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    def execute(job: tuple) -> dict:
        task_id, source, sightings, output = job
        try:
            return render_video(source, sightings, output, task_id=task_id,
                                ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin,
                                font_path=Path(font_path), threads=threads, overwrite=overwrite)
        except Exception as exc:
            return {"task_id": task_id, "video_id": source.stem,
                    "status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    def report() -> dict:
        done = {r["video_id"] for r in results}
        return {"policy_version": OVERLAY_POLICY_VERSION, "videos": len(jobs),
                "completed": sum(r["status"] == "completed" for r in results),
                "skipped": sum(r["status"] == "skipped" for r in results),
                "failed": sum(r["status"] == "failed" for r in results),
                "pending": [p.stem for _, p, _, _ in jobs if p.stem not in done],
                "retry": [r["video_id"] for r in results if r["status"] == "failed"],
                "results": sorted(results, key=lambda r: (r["task_id"], r["video_id"]))}

    atomic_write_json(report_path, report())
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(execute, job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
            atomic_write_json(report_path, report())
    return report()
