"""Dataset discovery, leak-free splitting, normalization, and mask-safe resizing."""

from __future__ import annotations

import json
import random
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - lightweight login-node stdlib check
    np = None  # type: ignore[assignment]

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - allows stdlib split checks without torch
    torch = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[misc,assignment]


IMG_EXTS = {".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp", ".npy"}

_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(.+)$")
_GWY_COPY_RE = re.compile(r"^(.+?\.gwy)(?:\s*\(\d+\))?$", re.IGNORECASE)


def discover_images(images_dir: Path | str) -> List[Path]:
    """Return sorted valid image paths, skipping non-image files (Thumbs.db, .ipynb, etc.)."""
    root = Path(images_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {root}")
    files = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    if not files:
        raise RuntimeError(f"No valid image files found in {root}")
    return files


def _read_header_subtype(path: Path) -> str:
    """Classify image by extension, dimensions, and channel count using lightweight header reads."""
    ext = path.suffix.lower()
    try:
        if ext == ".png":
            with open(path, "rb") as fp:
                hdr = fp.read(26)
            if hdr[:8] == b"\x89PNG\r\n\x1a\n":
                w, h, _bd, ct = struct.unpack(">IIBB", hdr[16:26])
                ch = 3 if ct in (2, 6) else 1
                return f"png_{w}x{h}_c{ch}"
        elif ext in (".tif", ".tiff"):
            with open(path, "rb") as fp:
                hdr = fp.read(8)
                endian = "<" if hdr[:2] == b"II" else (">" if hdr[:2] == b"MM" else None)
                if endian:
                    _magic, ifd_off = struct.unpack(endian + "HI", hdr[2:8])
                    fp.seek(ifd_off)
                    n_entries = struct.unpack(endian + "H", fp.read(2))[0]
                    tags: Dict[int, Tuple[int, int, int]] = {}
                    for _ in range(n_entries):
                        tag, typ, cnt, vb = struct.unpack(endian + "HHII", fp.read(12))
                        val = (
                            struct.unpack(endian + "H", struct.pack(endian + "I", vb)[:2])[0]
                            if (typ == 3 and cnt == 1)
                            else vb
                        )
                        tags[tag] = (typ, cnt, val)
                    w = tags.get(256, (0, 0, 0))[2]
                    h = tags.get(257, (0, 0, 0))[2]
                    spp = tags.get(277, (0, 1, 1))[2]
                    return f"tiff_{w}x{h}_c{spp}"
    except Exception:
        pass
    return f"other_{ext.lstrip('.')}"


def infer_base_group_key(filename: str) -> str:
    """Group duplicate copies (e.g. `002.gwy (2).tiff`) and session dates together."""
    stem = Path(filename).stem
    date_match = _DATE_RE.match(stem)
    if date_match:
        return f"date_{date_match.group(1)}"
    gwy_match = _GWY_COPY_RE.match(stem)
    if gwy_match:
        return f"gwy_{gwy_match.group(1).lower()}"
    cleaned = re.sub(r"\s*\(\d+\)$", "", stem).strip().lower()
    return f"file_{cleaned}"


def _build_split_groups(files: Sequence[Path], chunk_size: int = 15) -> Dict[str, List[Path]]:
    """
    Build leakage-resistant groups stratified by (subtype, base_group).

    Large same-day timestamped acquisition sequences are divided into contiguous
    temporal chunks of `chunk_size` frames so adjacent frames stay together while
    allowing every subtype/date regime to contribute to train/val/test.
    """
    buckets: Dict[Tuple[str, str], List[Path]] = defaultdict(list)
    for f in sorted(files, key=lambda p: p.name):
        subtype = _read_header_subtype(f)
        base_key = infer_base_group_key(f.name)
        buckets[(subtype, base_key)].append(f)

    groups: Dict[str, List[Path]] = {}
    for (subtype, base_key), members in sorted(buckets.items()):
        members_sorted = sorted(members, key=lambda p: p.name)
        if base_key.startswith("date_") and len(members_sorted) > chunk_size:
            n_chunks = max(1, (len(members_sorted) + chunk_size - 1) // chunk_size)
            for idx in range(n_chunks):
                chunk = members_sorted[idx * chunk_size:(idx + 1) * chunk_size]
                groups[f"{subtype}::{base_key}::chunk{idx:03d}"] = chunk
        else:
            groups[f"{subtype}::{base_key}"] = members_sorted
    return groups


def create_or_load_splits(
    images_dir: Path | str,
    splits_path: Path | str,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    """Create deterministic group-stratified train/val/test splits or load existing splits.json."""
    splits_file = Path(splits_path)
    if splits_file.exists() and not overwrite:
        with open(splits_file, "r", encoding="utf-8") as fh:
            return json.load(fh)

    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0")

    files = discover_images(images_dir)
    groups = _build_split_groups(files)

    # Organize groups by subtype so each split gets proportional representation
    by_subtype: Dict[str, List[Tuple[str, List[Path]]]] = defaultdict(list)
    for gkey, members in groups.items():
        subtype = gkey.split("::", 1)[0]
        by_subtype[subtype].append((gkey, members))

    rng = random.Random(seed)
    split_files: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_subtypes: Dict[str, Dict[str, int]] = {
        "train": defaultdict(int),
        "val": defaultdict(int),
        "test": defaultdict(int),
    }

    for subtype, st_groups in sorted(by_subtype.items()):
        st_groups_shuffled = list(st_groups)
        rng.shuffle(st_groups_shuffled)
        total_st = sum(len(m) for _, m in st_groups_shuffled)
        target_val = max(1, round(total_st * val_frac)) if len(st_groups_shuffled) >= 3 else 0
        target_test = max(1, round(total_st * test_frac)) if len(st_groups_shuffled) >= 3 else 0

        counts = {"train": 0, "val": 0, "test": 0}
        # Fill val and test first with small groups up to target, rest to train
        for gkey, members in st_groups_shuffled:
            n = len(members)
            if counts["val"] < target_val and (counts["val"] + n <= target_val + max(2, n // 2) or counts["val"] == 0):
                dest = "val"
            elif counts["test"] < target_test and (counts["test"] + n <= target_test + max(2, n // 2) or counts["test"] == 0):
                dest = "test"
            else:
                dest = "train"
            counts[dest] += n
            split_subtypes[dest][subtype] += n
            for p in members:
                split_files[dest].append(str(p))

        # Safety check: ensure train is non-empty for every subtype
        if counts["train"] == 0 and st_groups_shuffled:
            raise RuntimeError(f"Subtype {subtype} ended up with 0 train images")

    for k in split_files:
        split_files[k] = sorted(split_files[k])

    payload = {
        "images_dir": str(Path(images_dir).resolve()),
        "seed": seed,
        "fractions": {"train": train_frac, "val": val_frac, "test": test_frac},
        "counts": {k: len(v) for k, v in split_files.items()},
        "subtypes": {k: dict(sorted(v.items())) for k, v in split_subtypes.items()},
        "splits": split_files,
    }
    splits_file.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def to_grayscale_float(arr) -> "np.ndarray":
    """Convert any supported microscopy image array to 2D float32 (H, W)."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2:
        return a
    if a.ndim == 3:
        if a.shape[-1] in (3, 4):
            return a[..., :3].mean(axis=-1).astype(np.float32)
        if a.shape[-1] == 1:
            return a[..., 0].astype(np.float32)
        if a.shape[0] < a.shape[-1] and a.shape[-1] > 4:
            # Multi-channel stack (C, H, W) -> first channel
            return a[0].astype(np.float32)
    raise ValueError(f"Unsupported image shape for grayscale conversion: {a.shape}")


def normalize_to_model(
    img2d: "np.ndarray",
    damaged_mask: Optional["np.ndarray"] = None,
) -> Tuple["np.ndarray", float, float]:
    """
    Min-max normalize a 2D image to [-1, 1] using ONLY known pixels when mask is given.

    damaged_mask convention: True = damaged/missing (matches scar.py / evaluate.py).
    """
    a = np.asarray(img2d, dtype=np.float32)
    if damaged_mask is not None:
        valid = a[~damaged_mask]
        if valid.size == 0:
            valid = a.ravel()
    else:
        valid = a.ravel()
    lo = float(np.nanmin(valid))
    hi = float(np.nanmax(valid))
    scale = max(hi - lo, 1e-6)
    norm = 2.0 * ((a - lo) / scale) - 1.0
    norm = np.nan_to_num(norm, nan=0.0).clip(-1.0, 1.0).astype(np.float32)
    return norm, lo, hi


def denormalize_from_model(norm2d: "np.ndarray", lo: float, hi: float) -> "np.ndarray":
    """Map [-1, 1] model predictions back to original intensity range [lo, hi]."""
    scale = max(hi - lo, 1e-6)
    return (lo + ((np.asarray(norm2d, dtype=np.float32) + 1.0) * 0.5) * scale).astype(np.float32)


def resize_clean_for_model(norm2d: "np.ndarray", target_size: int = 256) -> "np.ndarray":
    """Resize a normalized [-1, 1] 2D image to (target_size, target_size) float32."""
    from skimage.transform import resize

    if norm2d.shape == (target_size, target_size):
        return norm2d.astype(np.float32, copy=False)
    out = resize(
        norm2d.astype(np.float32),
        (target_size, target_size),
        order=1,
        preserve_range=True,
        anti_aliasing=True,
    )
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def resize_scarred_and_mask(
    norm2d: "np.ndarray",
    damaged_mask: "np.ndarray",
    target_size: int = 256,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Resize normalized scarred image and damaged_mask to model resolution without scar-value bleed.

    Returns:
        x_obs:     float32 tensor (1, 1, S, S) in [-1, 1], zeros at missing pixels.
        keep_mask: float32 tensor (1, 1, S, S), 1.0 = known/kept, 0.0 = missing/damaged.
    """
    from skimage.transform import resize

    damaged = np.asarray(damaged_mask, dtype=bool)
    keep = (~damaged).astype(np.float32)

    if norm2d.shape == (target_size, target_size):
        img_res = (norm2d * keep).astype(np.float32)
        keep_res = keep
    else:
        H, W = norm2d.shape
        # Normalized convolution on known pixels only so black/0 scars never bleed into neighbors
        num = resize(
            (norm2d * keep).astype(np.float32),
            (target_size, target_size),
            order=1,
            preserve_range=True,
            anti_aliasing=(H > target_size or W > target_size),
        )
        den = resize(
            keep,
            (target_size, target_size),
            order=1,
            preserve_range=True,
            anti_aliasing=(H > target_size or W > target_size),
        )
        img_res = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)
        img_res = np.clip(img_res, -1.0, 1.0).astype(np.float32)

        # Conservative mask resize: do not mark missing pixels as known when downsampling
        dmg_f = resize(
            damaged.astype(np.float32),
            (target_size, target_size),
            order=1,
            preserve_range=True,
            anti_aliasing=False,
        )
        dmg_res = dmg_f > 0.25
        # Guard against near-total masking from aggressive threshold on extreme masks
        if dmg_res.mean() > 0.98 and damaged.mean() < 0.95:
            dmg_res = dmg_f > 0.5
        keep_res = (~dmg_res).astype(np.float32)
        img_res = img_res * keep_res

    x_obs = torch.from_numpy(img_res).unsqueeze(0).unsqueeze(0)
    keep_t = torch.from_numpy(keep_res).unsqueeze(0).unsqueeze(0)
    return x_obs, keep_t


def map_samples_to_native(
    samples_model: "np.ndarray",
    scarred_orig: "np.ndarray",
    damaged_mask: "np.ndarray",
    lo: float,
    hi: float,
) -> Tuple["np.ndarray", "np.ndarray", "np.ndarray"]:
    """
    Map K stochastic model samples (K, S, S) in [-1, 1] back to native resolution,
    dtype, and channel layout with exact known-pixel data consistency.

    Returns:
        recon_native:   array matching scarred_orig.shape and scarred_orig.dtype
        std_native:     float32 (H, W) uncertainty map (0.0 on known pixels)
        samples_native: float32 (K, H, W) denormalized samples at native (H, W)
    """
    from skimage.transform import resize

    K = samples_model.shape[0]
    damaged = np.asarray(damaged_mask, dtype=bool)
    H, W = damaged.shape

    samples_native = np.empty((K, H, W), dtype=np.float32)
    for k in range(K):
        s_denorm = denormalize_from_model(samples_model[k], lo, hi)
        if s_denorm.shape != (H, W):
            S_h, S_w = s_denorm.shape
            s_denorm = resize(
                s_denorm,
                (H, W),
                order=1,
                preserve_range=True,
                anti_aliasing=(S_h > H or S_w > W),
            ).astype(np.float32)
        samples_native[k] = s_denorm

    mean_2d = samples_native.mean(axis=0)
    std_2d = samples_native.std(axis=0, ddof=1 if K > 1 else 0).astype(np.float32)
    std_2d[~damaged] = 0.0

    out = np.asarray(scarred_orig, dtype=np.float64).copy()
    if out.ndim == 2:
        out[damaged] = mean_2d[damaged]
    elif out.ndim == 3 and out.shape[-1] in (3, 4):
        # Preserve known pixels & alpha channel exactly; fill RGB channels equally in missing region
        out[damaged, :3] = mean_2d[damaged, None]
    elif out.ndim == 3 and out.shape[-1] == 1:
        out[damaged, 0] = mean_2d[damaged]
    else:
        raise ValueError(f"Unsupported scarred_orig shape: {out.shape}")

    if np.issubdtype(scarred_orig.dtype, np.integer):
        info = np.iinfo(scarred_orig.dtype)
        recon_native = np.clip(np.round(out), info.min, info.max).astype(scarred_orig.dtype)
    else:
        recon_native = out.astype(scarred_orig.dtype)

    return recon_native, std_2d, samples_native


class MicroscopyCleanDataset(Dataset):
    """Dataset of clean microscopy images normalized to [-1, 1] at model resolution."""

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        image_size: int = 256,
        train: bool = False,
        preload: bool = True,
        use_crop_aug: bool = True,
    ) -> None:
        from scar import read_image

        self.paths = [Path(p) for p in image_paths]
        self.image_size = int(image_size)
        self.train = bool(train)
        self.use_crop_aug = bool(use_crop_aug)
        self._read_image = read_image
        self._cache: Optional[List["np.ndarray"]] = None

        if preload:
            self._cache = [self._load_and_prep(p) for p in self.paths]

    def _load_and_prep(self, path: Path) -> "np.ndarray":
        arr = self._read_image(path)
        gray = to_grayscale_float(arr)
        norm, _, _ = normalize_to_model(gray, damaged_mask=None)
        return resize_clean_for_model(norm, self.image_size)

    def __len__(self) -> int:
        return len(self.paths)

    def _augment(self, img: "np.ndarray") -> "np.ndarray":
        if np.random.random() < 0.5:
            img = np.fliplr(img)
        if np.random.random() < 0.5:
            img = np.flipud(img)
        k = int(np.random.randint(0, 4))
        if k:
            img = np.rot90(img, k)
        if self.use_crop_aug and np.random.random() < 0.5:
            from skimage.transform import resize

            H, W = img.shape
            scale = float(np.random.uniform(0.85, 1.0))
            ch = max(16, int(round(H * scale)))
            cw = max(16, int(round(W * scale)))
            if ch < H and cw < W:
                y0 = int(np.random.randint(0, H - ch + 1))
                x0 = int(np.random.randint(0, W - cw + 1))
                crop = img[y0:y0 + ch, x0:x0 + cw]
                img = resize(
                    crop,
                    (H, W),
                    order=1,
                    preserve_range=True,
                    anti_aliasing=False,
                ).astype(np.float32)
        return np.ascontiguousarray(img, dtype=np.float32)

    def __getitem__(self, idx: int) -> "torch.Tensor":
        img = self._cache[idx].copy() if self._cache is not None else self._load_and_prep(self.paths[idx])
        if self.train:
            img = self._augment(img)
        return torch.from_numpy(img).unsqueeze(0)
