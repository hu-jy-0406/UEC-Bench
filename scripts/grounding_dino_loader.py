#!/usr/bin/env python3
"""Grounding DINO (SwinT-OGC) loader used by the prompt-entity recovery stage (scripts/gs_grounding_recovery.py).

Uses $GDINO_CONFIG / $GDINO_WEIGHTS when set; otherwise downloads the standard config and weights to
~/.cache/uec-bench/groundingdino on first use (scripts/setup_models.sh does this in advance).  The text encoder is
bert-base-uncased from the Hugging Face cache, or a local snapshot named by $GDINO_TEXT_ENCODER_PATH.
Compatibility patches (Transformers 5.x BERT helpers; the PyTorch deformable-attention path on ROCm) apply only
inside this process.
"""
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)
_MODELS = {}


class StrictModeError(RuntimeError):
    """A required model is unavailable."""


CACHE = Path(os.path.expanduser("~/.cache/uec-bench/groundingdino"))

_GDINO_WEIGHTS_URL = (
    "https://github.com/IDEA-Research/GroundingDINO/releases/download/"
    "v0.1.0-alpha/groundingdino_swint_ogc.pth"
)
_GDINO_CONFIG_URL = (
    "https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/"
    "groundingdino/config/GroundingDINO_SwinT_OGC.py"
)
def _download(url: str, dest: Path) -> Path:
    """Download `url` to `dest` if it doesn't exist. Returns dest."""
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    logger.info(f"[GroundingDINO] Downloading {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def _configure_miopen_cache() -> Path:
    """Ensure MIOpen has a writable node-local user/kernel database."""
    configured = (
        os.environ.get("MIOPEN_USER_DB_PATH", "").strip()
        or os.environ.get("MIOPEN_CUSTOM_CACHE_DIR", "").strip()
    )
    cache_dir = (
        Path(configured).expanduser()
        if configured
        else Path("/tmp") / f"eecbench-miopen-{os.getuid()}"
    )
    cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not cache_dir.is_dir() or not os.access(cache_dir, os.W_OK | os.X_OK):
        raise PermissionError(f"MIOpen cache directory is not writable: {cache_dir}")

    # These must be defined before importing torch/GroundingDINO. Respect an
    # explicit caller override, but make the ordinary interactive command safe.
    os.environ.setdefault("MIOPEN_USER_DB_PATH", str(cache_dir))
    os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", str(cache_dir))
    logger.info(f"[GroundingDINO] MIOpen cache directory: {cache_dir}")
    return cache_dir


def _configure_groundingdino_compat():
    """Apply process-local GroundingDINO compatibility before model build.

    GroundingDINO's BERT wrapper still calls helpers removed or changed in
    Transformers 5.x. Its CUDA-extension availability check also treats ROCm
    as CUDA, even though the bundled extension is NVIDIA-only. Configure both
    compatibility paths regardless of whether the caller supplied a pinned
    ``GDINO_TEXT_ENCODER_PATH`` so the normal evaluator command works without
    shell-specific exports.
    """
    import inspect
    import torch
    from groundingdino.models.GroundingDINO import ms_deform_attn
    from transformers import BertModel

    requested_backend = os.environ.get(
        "GDINO_MSDA_BACKEND", "auto"
    ).strip().lower()
    if requested_backend not in {"auto", "pytorch"}:
        raise ValueError(
            "GDINO_MSDA_BACKEND must be 'auto' or 'pytorch', "
            f"got {requested_backend!r}"
        )

    is_rocm = bool(getattr(torch.version, "hip", None))
    effective_backend = (
        "pytorch"
        if requested_backend == "pytorch" or (
            requested_backend == "auto" and is_rocm
        )
        else "extension"
    )
    if effective_backend == "pytorch":
        # ROCm reports through torch.cuda.is_available(), so upstream would
        # enter the NVIDIA-only extension branch. Reuse GroundingDINO's own
        # differentiable PyTorch implementation; inference needs no backward.
        def _pytorch_msda_apply(
            value, spatial_shapes, level_start_index,
            sampling_locations, attention_weights, im2col_step,
        ):
            return ms_deform_attn.multi_scale_deformable_attn_pytorch(
                value, spatial_shapes, sampling_locations, attention_weights,
            )

        ms_deform_attn.MultiScaleDeformableAttnFunction.apply = staticmethod(
            _pytorch_msda_apply
        )
        logger.info(
            "[Eval] GroundingDINO using PyTorch MSDA backend "
            f"(requested={requested_backend}, rocm={is_rocm})"
        )

    if not hasattr(BertModel, "get_head_mask"):
        # GroundingDINO's BertModelWarper still calls the helper removed in
        # Transformers 5.x. Its normal inference path passes head_mask=None,
        # but preserve the historical conversion for completeness.
        def _get_head_mask(
            self, head_mask, num_hidden_layers,
            is_attention_chunked=False,
        ):
            if head_mask is None:
                return [None] * num_hidden_layers
            if head_mask.dim() == 1:
                head_mask = head_mask[None, None, :, None, None]
                head_mask = head_mask.expand(
                    num_hidden_layers, -1, -1, -1, -1
                )
            elif head_mask.dim() == 2:
                head_mask = head_mask[:, None, :, None, None]
            if head_mask.dim() != 5:
                raise ValueError(
                    "head_mask must have dimension 1, 2, or 5; "
                    f"got {head_mask.dim()}"
                )
            dtype = next(self.parameters()).dtype
            head_mask = head_mask.to(dtype=dtype)
            if is_attention_chunked:
                head_mask = head_mask.unsqueeze(-1)
            return head_mask

        BertModel.get_head_mask = _get_head_mask

    # Transformers 5.x replaced the historical third positional `device`
    # parameter with `dtype`. BertModelWarper still passes a torch.device in
    # that position, so preserve the legacy call convention process-locally.
    extended_mask_params = list(
        inspect.signature(BertModel.get_extended_attention_mask).parameters
    )
    if len(extended_mask_params) > 3 and extended_mask_params[3] == "dtype":
        new_get_extended_attention_mask = BertModel.get_extended_attention_mask

        def _compat_get_extended_attention_mask(
            self, attention_mask, input_shape, device=None, dtype=None,
        ):
            return new_get_extended_attention_mask(
                self, attention_mask, input_shape, dtype=dtype
            )

        BertModel.get_extended_attention_mask = (
            _compat_get_extended_attention_mask
        )

    return torch


def get_grounding_dino(device: str = "cuda", strict: bool = True):
    """Load GroundingDINO. Uses $GDINO_CONFIG / $GDINO_WEIGHTS if set,
    otherwise downloads the standard SwinT_OGC weights+config to
    ~/.cache/uec-bench/groundingdino/ on first use."""
    if "gdino" not in _MODELS:
        try:
            _configure_miopen_cache()
            from groundingdino.util.inference import load_model
            torch = _configure_groundingdino_compat()
            cfg = os.environ.get("GDINO_CONFIG", "").strip()
            wts = os.environ.get("GDINO_WEIGHTS", "").strip()
            if not (cfg and os.path.exists(cfg)):
                cfg = str(_download(
                    _GDINO_CONFIG_URL,
                    CACHE / "GroundingDINO_SwinT_OGC.py",
                ))
            if not (wts and os.path.exists(wts)):
                wts = str(_download(
                    _GDINO_WEIGHTS_URL,
                    CACHE / "groundingdino_swint_ogc.pth",
                ))
            text_encoder_path = os.environ.get(
                "GDINO_TEXT_ENCODER_PATH", ""
            ).strip()
            if text_encoder_path:
                if not os.path.isdir(text_encoder_path):
                    raise FileNotFoundError(
                        "GDINO_TEXT_ENCODER_PATH is not a directory: "
                        f"{text_encoder_path}"
                    )
                # GroundingDINO's stock config names bert-base-uncased.
                # Allow a pinned local snapshot so an evaluation node never
                # needs to reach HuggingFace or a shared mutable cache.
                from groundingdino.models import build_model
                from groundingdino.util.misc import clean_state_dict
                from groundingdino.util.slconfig import SLConfig

                args = SLConfig.fromfile(cfg)
                args.device = device
                args.text_encoder_type = text_encoder_path
                model = build_model(args)
                checkpoint = torch.load(wts, map_location="cpu")
                model.load_state_dict(
                    clean_state_dict(checkpoint["model"]), strict=False
                )
                model.eval()
            else:
                model = load_model(cfg, wts, device=device)
            _MODELS["gdino"] = (model, device)
            logger.info("[GroundingDINO] Loaded GroundingDINO")
        except Exception as e:
            if strict:
                raise StrictModeError(
                    f"GroundingDINO unavailable: {e}. With network access "
                    f"this should auto-download; otherwise point "
                    f"GDINO_CONFIG and GDINO_WEIGHTS at local paths."
                )
            logger.warning(f"[GroundingDINO] GroundingDINO not available: {e}")
            _MODELS["gdino"] = None
    return _MODELS["gdino"]
