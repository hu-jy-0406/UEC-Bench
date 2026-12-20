#!/usr/bin/env bash
# Download the third-party code and model weights the evaluator uses (run once, with network access).
#   bash scripts/setup_models.sh
# Every file is pinned (commit, revision or SHA-256), so every installation runs the same detectors as the paper.
#   detector/WeDetect                         WeChatCV/WeDetect code at commit dd302dba
#   detector/weights/wedetect_base_uni.pth    fushh7/WeDetect (Hugging Face) at revision 3b9d0670
#   ~/.cache/uec-bench/groundingdino/         Grounding DINO SwinT-OGC config and weights (or $GDINO_CONFIG/$GDINO_WEIGHTS)
#   Hugging Face cache                        bert-base-uncased, the Grounding DINO text encoder
#   ~/.cache/uec-bench/dinov2-base            facebook/dinov2-base (or $EECBENCH_DINOV2_PATH)
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON:-python}

WEDETECT_COMMIT=dd302dba0069ace1b05816bafbc3fa1dbd6aa68c
WD="$ROOT/detector/WeDetect"
if [[ ! -d "$WD/.git" ]]; then
  git clone --quiet https://github.com/WeChatCV/WeDetect.git "$WD"
fi
git -C "$WD" fetch --quiet origin
git -C "$WD" checkout --quiet "$WEDETECT_COMMIT"
echo "WeDetect code: $WD at $(git -C "$WD" rev-parse --short HEAD)"

ROOT="$ROOT" "$PY" - <<'PY'
import hashlib, os, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

root = Path(os.environ['ROOT'])
sys.path.insert(0, str(root / 'scripts'))
import grounding_dino_loader as gd


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check(path, expected):
    actual = sha(path)
    if actual != expected:
        raise SystemExit(f'{path}: SHA-256 {actual}, expected {expected}')
    print(f'ok  {path}')


weights = hf_hub_download('fushh7/WeDetect', 'wedetect_base_uni.pth', revision='3b9d0670cbf300d0b48f900ae87a6c4785d88939',
                          local_dir=root / 'detector' / 'weights')
check(weights, 'e595578aeeb5f2a36cca383c23279cf7ea72e0bfb7c546dc39420359bf2d2c82')

config = os.environ.get('GDINO_CONFIG') or gd._download(gd._GDINO_CONFIG_URL, gd.CACHE / 'GroundingDINO_SwinT_OGC.py')
check(config, '172e80017f9395668a9cb5d1b8bd9d061c0e360471c6ed673c83b69bb14399f1')
model = os.environ.get('GDINO_WEIGHTS') or gd._download(gd._GDINO_WEIGHTS_URL, gd.CACHE / 'groundingdino_swint_ogc.pth')
check(model, '3b3ca2563c77c69f651d7bd133e97139c186df06231157a64c507099c52bc799')
snapshot_download('bert-base-uncased', allow_patterns=['config.json', 'tokenizer.json', 'tokenizer_config.json',
                                                       'vocab.txt', 'model.safetensors'])
print('ok  bert-base-uncased (Hugging Face cache)')

dino = Path(os.environ.get('EECBENCH_DINOV2_PATH') or Path.home() / '.cache/uec-bench/dinov2-base')
snapshot_download('facebook/dinov2-base', local_dir=dino,
                  allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors'])
print(f'ok  {dino}')
PY
echo "Models ready."
