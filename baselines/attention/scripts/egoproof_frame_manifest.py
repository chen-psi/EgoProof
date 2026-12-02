"""Frame manifest for HF-engine runs: the frames a vLLM 0.31 Qwen3-VL server would load (no server needed).

For each video of a request manifest, vLLM's own Qwen3VLVideoBackend chooses the frame indices from the
file's metadata and the server's media_io_kwargs (cluster/config/models.sh); clips that yield fewer frames
than the cap are padded exactly as vllm_probe --pad-to does. Each row matches what
diagnostics.egoproof_trace.probe_frames reads from probe logs, so hf_release accepts either source.

    python -I scripts/egoproof_frame_manifest.py --requests <run>/requests/<model>.jsonl \
        --out <manifest>.jsonl [--question-ids docs/egoproof_attn_dev_ids.txt] \
        [--check-run <run> --check-model qwen3.6-27b]

``--check-*`` compares every video also present in that model's probe logs and fails on any difference.
Run with the vLLM 0.31 environment (hk2-glm).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MAX_FRAMES = 32
SAMPLING_FPS = 30


def media_io_kwargs(max_frames=MAX_FRAMES, fps=SAMPLING_FPS):
    """Server defaults merged with the release client's per-request kwargs (identical values)."""
    return {'num_frames': max_frames, 'max_frames': max_frames, 'fps': float(fps),
            'frame_sample_mode': 'uniform_last_frame', 'max_fps': fps}


def pad(indices, target):
    """vllm_probe._pad: repeat neighbouring frames up to ``target``, first and last kept."""
    count = len(indices)
    if not target or count == 0 or count >= target:
        return list(indices)
    return [int(indices[round(k * (count - 1) / (target - 1))]) for k in range(target)]


def frames_for(path, kwargs, pad_to):
    from vllm.multimodal.video import Qwen3VLVideoBackend
    data = Path(path).read_bytes()
    _, metadata = Qwen3VLVideoBackend.load_bytes(data, **kwargs)
    indices = pad([int(i) for i in metadata['frames_indices']], pad_to)
    return indices, {k: metadata[k] for k in ('fps', 'duration', 'total_num_frames')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--requests', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--question-ids')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--check-run')
    parser.add_argument('--check-model')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from egoproof.diagnostics.egoproof_trace import probe_frames
    wanted = set(Path(args.question_ids).read_text().split()) if args.question_ids else None
    paths = []
    for line in Path(args.requests).read_text().splitlines():
        request = json.loads(line)
        if wanted is None or request['question_id'] in wanted:
            paths += [m['path'] for m in request['media'] if m['path'] not in paths]
    probe = probe_frames(args.check_run, args.check_model) if args.check_run else {}
    if args.limit:
        checked = [p for p in paths if p in probe] if probe else paths
        paths = checked[:args.limit]
    out = Path(args.out)
    done = {}
    if out.is_file():
        done = {row['path']: row for row in map(json.loads, out.read_text().splitlines())}
    kwargs = media_io_kwargs()
    mismatches = compared = 0
    with out.open('a', encoding='utf-8') as stream:
        for n, path in enumerate(paths, 1):
            if path in done:
                row = done[path]; value = (row['frame_indices'], row['metadata'])
            else:
                value = frames_for(path, kwargs, MAX_FRAMES)
                stream.write(json.dumps({'path': path, 'frame_indices': value[0], 'metadata': value[1],
                                         'media_io_kwargs': kwargs, 'pad_to': MAX_FRAMES}) + '\n')
                stream.flush()
            if path in probe:
                compared += 1
                if (list(probe[path][0]), probe[path][1]) != (value[0], value[1]):
                    mismatches += 1
                    print(f'MISMATCH {path}: manifest {value} probe {probe[path]}', file=sys.stderr)
            if n % 50 == 0:
                print(f'{n}/{len(paths)} videos', flush=True)
    print(json.dumps({'videos': len(paths), 'compared_with_probe': compared, 'mismatches': mismatches}))
    return 1 if mismatches else 0


if __name__ == '__main__':
    sys.exit(main())
