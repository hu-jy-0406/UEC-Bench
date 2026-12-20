#!/usr/bin/env python3
"""Evaluate a worklist of generated videos with the current default pipeline on a CUDA server (2026-11-16).

Per task (one model x one episode), in its own folder <runs>/<task_id>/:
  prepare   scripts/prepare_case.py: keyframes at the recorded shot ranges,
            the episode's current contract and its compiled requirement package -> prepare/case
  pipeline  scripts/run_vl_vv_pipeline.py --mode full on that case (default chain v6, unspecified-object check on),
            all model calls through the API loader (default scripts/openrouter_env.sh) -> results/

Each video holds one GPU slot for its whole pipeline. With --slots-per-gpu above 1, several videos share a GPU and
the per-GPU lock (EECBENCH_GPU_LOCK_DIR) lets one GPU stage run at a time; the idle check still runs inside the lock,
so the evaluation GPUs must not run anything else (no generation jobs). A finished stage leaves stages/<name>.done;
rerunning the driver resumes. An interrupted stage starts again: its partial folder is moved to *.interrupted_<time>.
Status rows: <runs>/status.jsonl; scores of finished tasks: <runs>/scores.jsonl.
"""
import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
PREPARE = SCRIPTS / 'prepare_case.py'
PIPELINE = SCRIPTS / 'run_vl_vv_pipeline.py'
sys.path.insert(0, str(SCRIPTS))
import gpu_platform  # noqa: E402

LOCK = threading.Lock()


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + '\n')


def append(path, row):
    with LOCK, open(path, 'a') as h:
        h.write(json.dumps(dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), **row), ensure_ascii=False) + '\n')


def done(base, name):
    return (base / 'stages' / f'{name}.done').is_file()


def mark(base, name, **extra):
    write(base / 'stages' / f'{name}.done', dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), **extra))


def move_aside(path):
    if path.exists():
        path.rename(path.with_name(f'{path.name}.interrupted_{time.strftime("%Y%m%d_%H%M%S")}'))


def run(base, name, cmd, env, loader=None):
    (base / 'logs').mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(base / 'logs' / f'{name}.log', 'w') as h:
        rc = subprocess.call(([str(loader)] if loader else []) + [str(c) for c in cmd], stdout=h,
                             stderr=subprocess.STDOUT, cwd=str(ROOT), env=env)
    return rc, round(time.time() - start, 1)


def task_rows(paths):
    rows = []
    for path in paths:
        rows += [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = [r['task_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate task IDs across worklists')
    return rows


def evaluate(task, worklist, args, gpus, env):
    base = args.runs / task['task_id']
    status = args.runs / 'status.jsonl'
    if args.no_new_after and time.time() > args.no_new_after and not done(base, 'pipeline'):
        return 'not started: --no-new-after passed (allocation ending)'
    work, out = base / 'prepare', base / 'results'
    if not done(base, 'pipeline') and any(base.glob('results*')):
        # an interrupted pipeline writes detection output into the prepared case: prepare again (zero model calls)
        (base / 'stages' / 'prepare.done').unlink(missing_ok=True)
    if not done(base, 'prepare'):
        move_aside(work)
        rc, sec = run(base, 'prepare', [args.python, PREPARE, '--task', worklist, '--task-id', task['task_id'],
                                        '--work-root', work], env)
        append(status, dict(task=task['task_id'], stage='prepare', exit_code=rc, seconds=sec))
        if rc:
            return 'failed at prepare'
        mark(base, 'prepare', seconds=sec)
    if not done(base, 'pipeline'):
        move_aside(out)
        gpu = gpus.get()
        try:
            device = ['--frontend-device', 'cpu'] if args.cpu_frontend else [
                '--gpu', gpu[0], '--gpu-uuid', gpu[1], '--gpu-python', args.gpu_python]
            rc, sec = run(base, 'pipeline', [args.python, PIPELINE, '--case', work / 'case', '--output', out, '--mode',
                                             'full', *device, '--shot-workers', str(args.shot_workers)],
                          env, loader=args.loader)
        finally:
            gpus.put(gpu)
        append(status, dict(task=task['task_id'], stage='pipeline', gpu=gpu[0], exit_code=rc, seconds=sec))
        if rc:
            return 'failed at pipeline'
        mark(base, 'pipeline', seconds=sec, gpu=gpu[0])
        result = json.loads((out / 'episode_scoring/result.json').read_text())
        append(args.runs / 'scores.jsonl', dict(task=task['task_id'], episode_id=task['episode_id'],
                                                model=task['model_name'], scores=result.get('scores'),
                                                usage=result.get('usage')))
    return 'success'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--worklist', type=Path, action='append', required=True)
    p.add_argument('--runs', type=Path, required=True)
    p.add_argument('--gpu', action='append',
                   help='Physical GPU index (repeatable); on the ROCm cluster INDEX=UUID from an idle probe')
    p.add_argument('--slots-per-gpu', type=int, default=1)
    p.add_argument('--cpu-frontend', type=int, metavar='WORKERS',
                   help='No GPU: WeDetect and Grounding DINO on CPU, DINO deferred (pipeline --frontend-device cpu); '
                        'WORKERS videos at a time. Allowed on the cluster inside an owned allocation.')
    p.add_argument('--shot-workers', type=int, default=3)
    p.add_argument('--python', default=sys.executable, help='Python of the pipeline environment')
    p.add_argument('--gpu-python', default=os.environ.get('EECBENCH_GPU_PYTHON') or sys.executable,
                   help='Python for the DINO and Grounding DINO GPU stages')
    p.add_argument('--provider', choices=('openrouter', 'openai'), default='openrouter')
    p.add_argument('--limit', type=int, help='Only the first N tasks (smoke test)')
    p.add_argument('--no-new-after', type=float, help='Unix time after which no new task starts (before an allocation ends)')
    p.add_argument('--task-id', action='append', help='Only these task IDs')
    args = p.parse_args()
    if not args.cpu_frontend and gpu_platform.platform() not in ('cuda', 'rocm'):
        raise SystemExit('GPU mode needs nvidia-smi (CUDA) or rocm-smi (ROCm cluster)')
    if not args.cpu_frontend and not args.gpu:
        raise SystemExit('--gpu required unless --cpu-frontend')
    args.loader = SCRIPTS / ('openrouter_env.sh' if args.provider == 'openrouter' else 'openai_api_env.sh')
    args.runs = args.runs.resolve()
    args.runs.mkdir(parents=True, exist_ok=True)
    rows = []
    for wl in args.worklist:
        rows += [(r, wl.resolve()) for r in task_rows([wl])]
    if args.task_id:
        rows = [(r, wl) for r, wl in rows if r['task_id'] in set(args.task_id)]
    if args.limit:
        rows = rows[:args.limit]
    gpus = queue.Queue()
    if args.cpu_frontend:
        for _ in range(args.cpu_frontend):
            gpus.put(('cpu', None))
        workers = args.cpu_frontend
    else:
        for spec in args.gpu:
            index, _, uuid = spec.partition('=')
            if gpu_platform.is_cuda():
                uuid = gpu_platform.cuda_check(int(index))['uuid']  # each evaluation GPU must be idle at launch
            elif not uuid:
                raise SystemExit('ROCm: pass --gpu INDEX=UUID from the idle probe (the pipeline guard rechecks it)')
            for _ in range(args.slots_per_gpu):
                gpus.put((index, uuid))
        workers = len(args.gpu) * args.slots_per_gpu
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
               EECBENCH_REVIEW_PYTHON=args.python, EECBENCH_GPU_PYTHON=args.gpu_python,
               EECBENCH_API_MODEL=env.get('EECBENCH_API_MODEL', 'gpt-6-luna'))
    if args.cpu_frontend:
        env.update(ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='')
    elif args.slots_per_gpu > 1:
        env.setdefault('EECBENCH_GPU_LOCK_DIR', str(args.runs / '.gpu_locks'))
        Path(env['EECBENCH_GPU_LOCK_DIR']).mkdir(parents=True, exist_ok=True)
    write(args.runs / f'driver_{time.strftime("%Y%m%d_%H%M%S")}.json', dict(
        argv=sys.argv, tasks=len(rows), gpus=args.gpu, slots_per_gpu=args.slots_per_gpu, cpu_frontend=args.cpu_frontend,
        platform=gpu_platform.platform(), provider=args.provider))
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(evaluate, r, wl, args, gpus, env): r['task_id'] for r, wl in rows}
        for future, tid in futures.items():
            try:
                results[tid] = future.result()
            except Exception as exc:  # noqa: BLE001 - record and continue with the other tasks
                results[tid] = f'error: {exc}'
            print(tid, results[tid], flush=True)
    failed = {k: v for k, v in results.items() if v != 'success'}
    write(args.runs / 'summary.json', dict(tasks=len(results), success=len(results) - len(failed), failed=failed))
    print(f'{len(results) - len(failed)}/{len(results)} succeeded; failures: {sorted(failed)}')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
