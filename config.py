"""Central configuration and repository paths for Challenge 1.2 Restora-Flow."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union


# Paths. Set them with environment variables (IMAGES_DIR, RESTORA_MEDICAL_DIR, STARTER_KIT_DIR, or
# MIC_ROOT for all three), or put machine-specific defaults in a gitignored `local_paths.py` next to
# this file, e.g.  MIC_ROOT = "/data/MIC_2026"   (see README.md, "Setup").
_DEFAULT_MIC_ROOT = "/path/to/MIC_2026"  # placeholder
_LOCAL = Path(__file__).resolve().parent / "local_paths.py"
if _LOCAL.exists():
    _ns: dict = {}
    exec(compile(_LOCAL.read_text(), str(_LOCAL), "exec"), _ns)
    _DEFAULT_MIC_ROOT = str(_ns.get("MIC_ROOT", _DEFAULT_MIC_ROOT))
MIC_ROOT = Path(os.environ.get("MIC_ROOT", _DEFAULT_MIC_ROOT))
PIPELINE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = Path(os.environ.get("IMAGES_DIR", MIC_ROOT / "Images"))  # the 590 challenge images
RESTORA_MEDICAL_DIR = Path(os.environ.get("RESTORA_MEDICAL_DIR", MIC_ROOT / "Restora-Flow" / "medical"))
STARTER_KIT_DIR = Path(os.environ.get(
    "STARTER_KIT_DIR",
    MIC_ROOT
    / "2026_ML_for_Microscopy"
    / "1. Data Analysis & Reconstruction"
    / "1.2_Fill the Gaps: Probabilistic Microscopy Inpainting and Scan Prediction"
    / "starter_kit",
))
DEFAULT_RUN_DIR = PIPELINE_DIR / "runs" / "restora_flow_v1"
DEFAULT_SPLITS_PATH = PIPELINE_DIR / "splits_unified.json"

DEFAULT_TEST_RECIPES: List[str] = [
    "afm_scan",
    "undersampled_2x",
    "torn",
    "detector_dust",
    "pixel_dropouts",
    "aborted_scan",
]


def add_repo_paths() -> None:
    """Ensure upstream Restora-Flow/medical and starter_kit are importable."""
    for path in (RESTORA_MEDICAL_DIR, STARTER_KIT_DIR):
        p_str = str(path)
        if p_str not in sys.path:
            sys.path.insert(0, p_str)


@dataclass
class TrainConfig:
    """Model, training, validation, and inference configuration."""

    # Paths
    images_dir: str = str(IMAGES_DIR)
    out_dir: str = str(DEFAULT_RUN_DIR)
    splits_path: str = str(DEFAULT_SPLITS_PATH)

    # Data & splits
    image_size: int = 256
    in_channels: int = 1
    out_channels: int = 1
    stack_depth: int = 1
    stack_mode: str = "centered"
    strict_date_split: bool = True
    train_frac: float = 0.80
    val_frac: float = 0.10
    test_frac: float = 0.10
    preload_data: bool = True
    use_crop_aug: bool = True

    # Medical UNetModel architecture
    model_channels: int = 64
    num_res_blocks: int = 2
    channel_mult: str = "1,1,2,2,4,4"
    attention_resolutions: str = "16,8"
    dropout: float = 0.1
    use_scale_shift_norm: bool = True
    num_heads: int = 4

    # Optimization & OT Flow Matching
    batch_size: int = 16
    grad_accum: int = 1
    grad_checkpoint: bool = False
    t_repeats: int = 1
    gpu_cache: bool = True
    channels_last: bool = True
    compile_model: bool = False
    epochs: int = 1200
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 20
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    use_ot: bool = True
    amp: bool = True
    num_workers: int = 4
    seed: int = 42

    # Validation & checkpointing
    val_every: int = 20
    inpaint_val_every: int = 100
    save_every: int = 100
    val_fm_draws: int = 4
    val_inpaint_max_images: int = 8
    val_inpaint_samples: int = 4

    # Restora-Flow sampling defaults
    ode_steps: int = 64
    correction_steps: int = 1
    num_samples: int = 10
    sample_batch_size: int = 10
    max_infer_batch: int = 16
    clip_x1: float = 1.5
    test_recipes: List[str] = field(default_factory=lambda: list(DEFAULT_TEST_RECIPES))

    def to_dict(self) -> dict:
        return asdict(self)


def select_vram_tier(total_gb: float, grad_checkpoint: bool = False) -> Tuple[int, int, int]:
    """
    Choose (batch_size, grad_accum, sample_batch_size) calibrated to ~18.25 GB @ bs=16.
    Keeps effective batch size >= 16 on 16 GB GPUs via grad_accum=2 and scales up on 32 GB+.
    """
    if not grad_checkpoint:
        if total_gb < 18.0:
            return 8, 2, 8
        if total_gb < 28.0:
            return 16, 1, 10
        if total_gb < 44.0:
            return 24, 1, 16
        if total_gb < 100.0:
            return 32, 1, 16
        return 64, 1, 16

    if total_gb < 18.0:
        return 16, 1, 8
    if total_gb < 28.0:
        return 24, 1, 10
    if total_gb < 44.0:
        return 38, 1, 16
    if total_gb < 100.0:
        return 48, 1, 16
    return 64, 1, 16


def select_vram_speed_defaults(total_gb: float, grad_checkpoint: bool = False) -> Tuple[int, int]:
    """
    Choose (t_repeats, max_infer_batch) to trade surplus GPU VRAM for faster
    training convergence and multi-image batched inference.
    """
    if total_gb < 18.0:
        return 1, 16
    if total_gb < 28.0:
        return 1, 32
    if total_gb < 44.0:
        return (2 if grad_checkpoint else 1), 64
    if total_gb < 100.0:
        return (2 if grad_checkpoint else 1), 128
    return (4 if grad_checkpoint else 2), 256


def resolve_speed_config(
    device,
    t_repeats: Union[str, int] = "auto",
    max_infer_batch: Union[str, int] = "auto",
    grad_checkpoint: bool = False,
) -> Tuple[int, int]:
    """Resolve 'auto' t_repeats and max_infer_batch based on GPU VRAM."""
    is_auto_tr = isinstance(t_repeats, str) and t_repeats.strip().lower() == "auto"
    is_auto_mib = isinstance(max_infer_batch, str) and max_infer_batch.strip().lower() == "auto"

    if getattr(device, "type", "cpu") != "cuda":
        auto_tr, auto_mib = 1, 8
    else:
        import torch

        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        auto_tr, auto_mib = select_vram_speed_defaults(
            total_gb, grad_checkpoint=grad_checkpoint
        )

    res_tr = auto_tr if is_auto_tr else int(t_repeats)
    res_mib = auto_mib if is_auto_mib else int(max_infer_batch)
    if res_tr < 1 or res_mib < 1:
        raise ValueError("t_repeats and max_infer_batch must be >= 1")
    return res_tr, res_mib


def resolve_gpu_batch_config(
    device,
    batch_size: Union[str, int] = "auto",
    grad_accum: Optional[int] = None,
    sample_batch_size: Union[str, int] = "auto",
    grad_checkpoint: bool = False,
) -> Tuple[int, int, int, str]:
    """Resolve 'auto' batch/accumulation settings based on the active GPU's VRAM."""
    is_auto_bs = isinstance(batch_size, str) and batch_size.strip().lower() == "auto"
    is_auto_sbs = isinstance(sample_batch_size, str) and sample_batch_size.strip().lower() == "auto"

    if getattr(device, "type", "cpu") != "cuda":
        auto_bs, auto_accum, auto_sbs = 4, 1, 4
        gpu_info = "CPU"
    else:
        import torch

        props = torch.cuda.get_device_properties(device)
        total_gb = props.total_memory / (1024 ** 3)
        auto_bs, auto_accum, auto_sbs = select_vram_tier(
            total_gb, grad_checkpoint=grad_checkpoint
        )
        gpu_info = f"{props.name} ({total_gb:.2f} GB VRAM)"

    resolved_bs = auto_bs if is_auto_bs else int(batch_size)
    resolved_accum = (
        int(grad_accum)
        if grad_accum is not None
        else (auto_accum if is_auto_bs else 1)
    )
    resolved_sbs = auto_sbs if is_auto_sbs else int(sample_batch_size)

    if resolved_bs < 1 or resolved_accum < 1 or resolved_sbs < 1:
        raise ValueError("batch_size, grad_accum, and sample_batch_size must be >= 1")
    return resolved_bs, resolved_accum, resolved_sbs, gpu_info
