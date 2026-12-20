#!/usr/bin/env python3
"""GPU platform of the current machine: the AMD/ROCm Slurm cluster or a rented NVIDIA/CUDA server.

The pipeline's GPU stages (WeDetect, Grounding DINO, DINO) check that their GPU is idle and bind it by UUID. On the
cluster this uses rocm-smi, KFD process mappings, Slurm and ROCR_VISIBLE_DEVICES; those code paths are unchanged.
On a CUDA server the same checks use nvidia-smi and CUDA_VISIBLE_DEVICES, and there is no Slurm allocation to check.

Platform: EECBENCH_GPU_PLATFORM (rocm | cuda) when set, else rocm when rocm-smi is on PATH, else cuda when nvidia-smi
is on PATH, else none.
"""
import os
import shutil
import socket
import subprocess

IDLE_MEMORY_MIB = 100


def platform():
    value = os.environ.get('EECBENCH_GPU_PLATFORM', '').strip().lower()
    if value:
        if value not in ('rocm', 'cuda'):
            raise ValueError('EECBENCH_GPU_PLATFORM must be rocm or cuda')
        return value
    if shutil.which('rocm-smi'):
        return 'rocm'
    if shutil.which('nvidia-smi'):
        return 'cuda'
    return 'none'


def is_cuda():
    return platform() == 'cuda'


def visible_var():
    """Environment variable that restricts a process to one GPU."""
    return 'CUDA_VISIBLE_DEVICES' if is_cuda() else 'ROCR_VISIBLE_DEVICES'


def visible_env(uuid):
    return {visible_var(): uuid}


def visible_uuid():
    return os.environ.get(visible_var(), '')


def host_label():
    return f'local:{socket.gethostname()}'


def cuda_query(index):
    """UUID, utilization, used memory and compute processes of physical GPU `index` (nvidia-smi order)."""
    gpu = subprocess.check_output(['nvidia-smi', '-i', str(index), '--query-gpu=uuid,utilization.gpu,memory.used',
                                   '--format=csv,noheader,nounits'], text=True)
    uuid, util, mem = [x.strip() for x in gpu.strip().split(',')]
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                                    '--format=csv,noheader,nounits'], text=True)
    pids = [row.split(',')[1].strip() for row in apps.splitlines()
            if row.strip() and row.split(',')[0].strip() == uuid]
    return dict(index=int(index), uuid=uuid, utilization=int(util), memory_used_mib=int(mem), pids=pids,
                text=gpu + apps)


def cuda_check(index, uuid=None, shared=False):
    """Fail unless GPU `index` has the expected UUID and (unless shared) no utilization, memory or processes."""
    q = cuda_query(index)
    if uuid and q['uuid'] != uuid:
        raise RuntimeError(f'GPU {index} has UUID {q["uuid"]}, expected {uuid}')
    if not shared and (q['utilization'] != 0 or q['memory_used_mib'] > IDLE_MEMORY_MIB or q['pids']):
        raise RuntimeError(f'GPU {index} is not genuinely idle: {q["utilization"]}% used, '
                           f'{q["memory_used_mib"]} MiB, processes {q["pids"]}')
    return q
