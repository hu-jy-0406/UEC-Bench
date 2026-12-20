#!/usr/bin/env bash
# Run INSIDE an existing allocation after checking physical GPU availability.
set -euo pipefail
if [[ $# -lt 3 ]]; then
  echo 'Usage: run_local_detector.sh PHYSICAL_GPU PYTHON_BIN [detect_keyframes_local.py arguments...]' >&2
  exit 2
fi
physical_gpu=$1
python_bin=$2
shift 2
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# Do not combine HIP and ROCr masks: HIP indices are relative to the ROCr mask.
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# rocm-smi indices and ROCr ordinals can differ. Select the checked physical
# device by stable UUID instead of passing its rocm-smi index as a ROCr ordinal.
gpu_uuid=$("$python_bin" - "$physical_gpu" <<'PY_UUID'
import re, subprocess, sys
physical = int(sys.argv[1])
status = subprocess.check_output(['rocm-smi', '--showuniqueid'], text=True)
matches = re.findall(rf'GPU\[{physical}\]\s*:\s*Unique ID:\s*0x([0-9a-fA-F]+)', status)
if len(matches) != 1 or int(matches[0], 16) == 0:
    raise SystemExit('Cannot resolve checked physical GPU to unique UUID')
print('GPU-' + matches[0].lower().zfill(16))
PY_UUID
)
export ROCR_VISIBLE_DEVICES="$gpu_uuid"
printf 'GPU binding: rocm-smi index=%s ROCr UUID=%s\n' "$physical_gpu" "$gpu_uuid" >&2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
runtime_dir=$(mktemp -d /tmp/eec-local-detector.XXXXXX)
export MIOPEN_USER_DB_PATH="$runtime_dir/miopen-db"
export MIOPEN_CUSTOM_CACHE_DIR="$runtime_dir/miopen-cache"
export XDG_CACHE_HOME="$runtime_dir/cache"
export YOLO_CONFIG_DIR="$runtime_dir/ultralytics"
mkdir -p "$MIOPEN_USER_DB_PATH" "$MIOPEN_CUSTOM_CACHE_DIR" "$XDG_CACHE_HOME" "$YOLO_CONFIG_DIR"
exec "$python_bin" "$script_dir/detect_keyframes_local.py" "$@"
