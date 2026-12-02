"""CLI registration, with heavy model dependencies imported only on execution."""
from __future__ import annotations

from .models import EXTENSIONS, MODELS


def positive(value):
    import argparse
    number=int(value)
    if number<1:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return number


def shard(value):
    import argparse
    try:
        index,count=(int(v) for v in value.split('/'))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected K/N, e.g. 0/8') from exc
    if count<1 or not 0<=index<count:
        raise argparse.ArgumentTypeError('Expected 0 <= K < N')
    return index,count


def register(commands):
    parser=commands.add_parser('diagnostics',help='Local Hugging Face runs: attention traces and the attention-reallocation baselines')
    actions=parser.add_subparsers(dest='diagnostic_command',required=True)
    trace=actions.add_parser('egoproof-trace',help='EgoProof release answer-row attention traces at the option_prefix_v1 prefix (HF)')
    trace.add_argument('--run-dir',required=True,help='Release run directory with requests, results and vLLM probe logs')
    trace.add_argument('--model',choices=sorted(MODELS),required=True)
    trace.add_argument('--model-path',required=True)
    trace.add_argument('--trace-root',help='Write <trace-root>/<model>/ instead of <run-dir>/traces/<model>/')
    trace.add_argument('--chat-template-kwargs',help='JSON; the serving default (e.g. {"enable_thinking":false})')
    trace.add_argument('--condition',action='append',choices=['clean','neutral','helpful','misleading'],default=[])
    trace.add_argument('--question-id',action='append',default=[])
    trace.add_argument('--shard',type=shard,help='K/N by request hash')
    trace.add_argument('--limit',type=positive,help='Trace at most this many pending requests, for a smoke run')
    trace.add_argument('--max-failures',type=int,default=1000,help='Abort after more failed requests than this')
    if EXTENSIONS:
        EXTENSIONS.add_parsers(actions,models=MODELS,shard=shard,positive=positive)
    hf=actions.add_parser('egoproof-hf-release',help='EgoProof release run on the HF engine under FHI/AttnReal (docs/baselines/attention.md)')
    hf.add_argument('--source-run',required=True,help='vLLM release run of the same model: identity, requests and probe frames')
    hf.add_argument('--run-dir',required=True,help='New run directory for this intervention')
    hf.add_argument('--package',required=True,help='Release package the source run was planned on')
    hf.add_argument('--model',choices=sorted(MODELS),required=True)
    hf.add_argument('--model-path',required=True)
    hf.add_argument('--config',required=True,help='Intervention JSON (inline or a file), e.g. {"method":"none"}')
    hf.add_argument('--question-ids',help='File with one question ID per line (the dev subset)')
    hf.add_argument('--condition',action='append',choices=['clean','neutral','helpful','misleading'],default=[])
    hf.add_argument('--fixed-from',help='Score this HF/vLLM run\'s saved reasoning and answer prefix instead of generating')
    hf.add_argument('--frames-manifest',help='scripts/egoproof_frame_manifest.py output (instead of probe logs)')
    hf.add_argument('--frames-run',help='Run whose vLLM probe logs give the frames (default: --source-run)')
    hf.add_argument('--frames-model',help='Model whose probe logs give the frames (default: --model)')
    hf.add_argument('--record-sv',action='store_true',help='Store per-layer, per-head S_v of prefill and decode steps (dev profiling)')
    hf.add_argument('--record-sv-condition',action='append',choices=['clean','neutral','helpful','misleading'],default=[],
                    help='With --record-sv, record only requests of these conditions (repeatable)')
    hf.add_argument('--shard',type=shard,help='K/N by request hash')
    hf.add_argument('--limit',type=positive,help='Run at most this many pending requests')
    hf.add_argument('--max-failures',type=int,default=1000,help='Abort after more failed requests than this')
    hf.add_argument('--finalize',action='store_true',help='Export answers and the probability report (no GPU)')


def lock(path, mode):
    import fcntl
    stream=path.open('a')
    try:
        fcntl.flock(stream,mode|fcntl.LOCK_NB)
    except BlockingIOError as exc:
        stream.close()
        raise ValueError('Another diagnostic command owns this experiment or shard') from exc
    return stream


def dispatch(args):
    import fcntl
    command=args.diagnostic_command
    if command=='egoproof-trace':
        from .egoproof_trace import run, trace_root
        index,count=args.shard or (0,1)
        directory=trace_root(args)
        directory.mkdir(parents=True,exist_ok=True)
        with lock(directory/f'.trace.{index}of{count}.lock',fcntl.LOCK_EX):
            return run(args)
    if EXTENSIONS and command in EXTENSIONS.COMMANDS:
        return EXTENSIONS.run(command,args,lock)
    if command=='egoproof-hf-release':
        from pathlib import Path
        from .hf_release import run
        index,count=args.shard or (0,1)
        directory=Path(args.run_dir)
        directory.mkdir(parents=True,exist_ok=True)
        name='.finalize.lock' if args.finalize else f'.hf.{index}of{count}.lock'
        with lock(directory/name,fcntl.LOCK_EX):
            return run(args)
    raise ValueError(f'Unknown diagnostics command: {command}')
