#!/usr/bin/env python3
"""Evaluate one model's generated videos on UEC-Bench.

    python evaluate.py --videos /path/to/videos --model-name "My Model" --runs runs/my_model --gpu 0

Steps: build the worklist (scripts/build_worklist.py; see it for the two accepted video layouts), run every episode
through the evaluator (scripts/run_server_eval.py: keyframes, entity frontend, V-L and V-V detection, verification,
scoring), then print mean scores and API cost (scripts/summarize_runs.py). Rerunning the same command resumes.
All model calls go through the API key of --provider (OPENROUTER_API_KEY or OPENAI_API_KEY, see README).
Options not listed here are passed on to scripts/run_server_eval.py (e.g. --slots-per-gpu 3, --cpu-frontend 2).
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / 'scripts'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--videos', type=Path, required=True, help='One sub-folder per benchmark episode ID')
    p.add_argument('--model-name', required=True)
    p.add_argument('--model-id', help='Short ID for task names (default: from the model name)')
    p.add_argument('--runs', type=Path, required=True, help='Output folder (reuse it to resume)')
    p.add_argument('--limit', type=int, help='Only the first N benchmark episodes (e.g. 1 for a smoke test)')
    p.add_argument('--allow-missing', action='store_true', help='Skip episodes without a video folder')
    a, rest = p.parse_known_args()
    worklist = a.runs / 'worklist.jsonl'
    if not worklist.is_file():
        cmd = [sys.executable, SCRIPTS / 'build_worklist.py', '--videos', a.videos, '--model-name', a.model_name,
               '--output', worklist]
        cmd += ['--model-id', a.model_id] if a.model_id else []
        cmd += ['--limit', str(a.limit)] if a.limit else []
        cmd += ['--allow-missing'] if a.allow_missing else []
        subprocess.run([str(c) for c in cmd], check=True)
    else:
        print(f'Using the existing worklist {worklist}')
    rc = subprocess.call([sys.executable, str(SCRIPTS / 'run_server_eval.py'), '--worklist', str(worklist),
                          '--runs', str(a.runs), *rest])
    subprocess.call([sys.executable, str(SCRIPTS / 'summarize_runs.py'), str(a.runs)])
    sys.exit(rc)


if __name__ == '__main__':
    main()
