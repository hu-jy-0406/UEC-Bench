#!/usr/bin/env python3
"""Fail-closed idle-GPU guard for a CUDA server: check the GPU with nvidia-smi, bind it by UUID, exec the command.

    guard_gpu.py INDEX UUID COMMAND [ARGS...]

ROCm GPUs use scripts/guard_gpu_rocm.py; callers choose this
file only when scripts/gpu_platform.py reports cuda. EECBENCH_ALLOW_SHARED_GPU=1 skips the idle check but still
requires the UUID to match, as the ROCm guard does.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_platform  # noqa: E402


def main():
    if len(sys.argv) < 4:
        raise SystemExit('Usage: guard_gpu.py INDEX UUID COMMAND [ARGS...]')
    index, uuid, cmd = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    if not gpu_platform.is_cuda():
        raise SystemExit('scripts/guard_gpu.py is the CUDA guard; on ROCm use scripts/guard_gpu_rocm.py')
    if not uuid.startswith('GPU-'):
        raise SystemExit('GPU UUID must start with GPU-')
    shared = os.environ.get('EECBENCH_ALLOW_SHARED_GPU') == '1'
    try:
        q = gpu_platform.cuda_check(index, uuid, shared)
    except RuntimeError as exc:
        raise SystemExit(f'GPU not idle or UUID mismatch: {exc}')
    print(q['text'], flush=True)
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'
    print('GUARD PASS', time.time(), 'physical', index, 'UUID', uuid, flush=True)
    os.execvp(cmd[0], cmd)


if __name__ == '__main__':
    main()
