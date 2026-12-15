"""Dataset discovery, strict date-based splitting, 2.5D sequencing, normalization, and resizing."""

from __future__ import annotations

import json
import random
import re
import struct
from collections import defaultdict
from datetime import datetime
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

_DATE_TIME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})__(.+)$")
_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(.+)$")
_GWY_3DIGIT_RE = re.compile(r"^(\d{3})\.gwy\.tiff$", re.IGNORECASE)
_GWY_COPY2_RE = re.compile(r"^(\d{3})\.gwy\s*\((\d+)\)\.tiff$", re.IGNORECASE)
_GWY_2DIGIT_RE = re.compile(r"^(\d{2})\.gwy\.tiff$", re.IGNORECASE)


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


def classify_sequence_family(path: Path) -> str:
    """Classify an image into its acquisition sequence family."""
    name = path.name
    ext = path.suffix.lower()
    if _DATE_RE.match(path.stem):
        return "dated_png" if ext == ".png" else "dated_tiff"
    if _GWY_3DIGIT_RE.match(name):
        return "nondated_3digit"
    if _GWY_COPY2_RE.match(name):
        return "nondated_copy2"
    if _GWY_2DIGIT_RE.match(name):
        return "nondated_2digit"
    return "other"


def extract_acquisition_date(path: Path) -> Optional[str]:
    """Return YYYY-MM-DD acquisition date if present in filename, else None."""
    m = _DATE_RE.match(path.stem)
    return m.group(1) if m else None


def parse_frame_sort_key(path: Path) -> Tuple[int, float, str]:
    """Return a chronological sort key (family_order, numeric_timestamp_or_index, name)."""
    name = path.name
    m_dt = _DATE_TIME_RE.match(path.stem)
    if m_dt:
        dt = datetime.strptime(f"{m_dt.group(1)}_{m_dt.group(2)}", "%Y-%m-%d_%H-%M-%S")
        return (0, dt.timestamp(), name)
    m_d = _DATE_RE.match(path.stem)
    if m_d:
        dt = datetime.strptime(m_d.group(1), "%Y-%m-%d")
        return (0, dt.timestamp(), name)
    m3 = _GWY_3DIGIT_RE.match(name)
    if m3:
        return (1, float(int(m3.group(1))), name)
    mc = _GWY_COPY2_RE.match(name)
    if mc:
        return (2, float(int(mc.group(1))) + 0.01 * int(mc.group(2)), name)
    m2 = _GWY_2DIGIT_RE.match(name)
    if m2:
        return (3, float(int(m2.group(1))), name)
    return (4, 0.0, name)


def _pick_subset_closest(
    items: List[Tuple[str, List[Path]]],
    target: int,
    max_keep_remaining: int,
    rng: random.Random,
) -> Tuple[List[Tuple[str, List[Path]]], List[Tuple[str, List[Path]]]]:
    """Pick a subset of whole date groups whose total size is closest to `target`."""
    total = sum(len(m) for _, m in items)
    shuffled = list(items)
    rng.shuffle(shuffled)
    n = len(shuffled)

    if n <= 18:
        best_mask = None
        best_score = (float("inf"), float("inf"))
        for mask in range(1, 1 << n):
            sel_cnt = sum(len(shuffled[i][1]) for i in range(n) if (mask >> i) & 1)
            rem_cnt = total - sel_cnt
            if rem_cnt < max_keep_remaining:
                continue
            k_sel = bin(mask).count("1")
            score = (abs(sel_cnt - target), k_sel)
            if score < best_score:
                best_score = score
                best_mask = mask
        if best_mask is not None:
            chosen = [shuffled[i] for i in range(n) if (best_mask >> i) & 1]
            rest = [shuffled[i] for i in range(n) if not ((best_mask >> i) & 1)]
            return chosen, rest

    # Fallback greedy for large group counts
    chosen, rest = [], []
    acc = 0
    for item in shuffled:
        cnt = len(item[1])
        if total - (acc + cnt) >= max_keep_remaining and (
            acc == 0 or abs((acc + cnt) - target) <= abs(acc - target)
        ):
            chosen.append(item)
            acc += cnt
        else:
            rest.append(item)
    return chosen, rest


def create_or_load_splits(
    images_dir: Path | str,
    splits_path: Path | str,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    """
    Create deterministic leak-free train/val/test splits or load existing splits.json.

    - Dated PNGs and dated TIFFs are grouped strictly by whole acquisition date
      (YYYY-MM-DD), guaranteeing zero same-date leakage across train/val/test.
    - Non-dated ordered .gwy.tiff sequences are split into contiguous chronological
      blocks (train -> val -> test) rather than interleaved.
    """
    splits_file = Path(splits_path)
    if splits_file.exists() and not overwrite:
        with open(splits_file, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
        if existing.get("strict_date_split", False):
            return existing

    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0")

    files = discover_images(images_dir)
    rng = random.Random(seed)

    split_files: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_subtypes: Dict[str, Dict[str, int]] = {
        "train": defaultdict(int),
        "val": defaultdict(int),
        "test": defaultdict(int),
    }
    split_dates: Dict[str, set] = {"train": set(), "val": set(), "test": set()}

    by_family: Dict[str, List[Path]] = defaultdict(list)
    for f in files:
        by_family[classify_sequence_family(f)].append(f)

    # 1. Assign dated families globally by whole acquisition date so identical dates
    #    across .tif/.tiff (e.g. 2022-04-19) never cross splits.
    dated_by_date: Dict[str, List[Path]] = defaultdict(list)
    dated_png_dates = set()
    for fam in ("dated_png", "dated_tiff"):
        for f in by_family.get(fam, []):
            d = extract_acquisition_date(f)
            if d is None:
                continue
            dated_by_date[d].append(f)
            if fam == "dated_png":
                dated_png_dates.add(d)

    png_date_items = sorted((d, dated_by_date[d]) for d in dated_png_dates)
    tiff_only_items = sorted(
        (d, members) for d, members in dated_by_date.items() if d not in dated_png_dates
    )

    for fam_name, date_items in (("dated_png", png_date_items), ("dated_tiff", tiff_only_items)):
        if not date_items:
            continue
        total_n = sum(len(m) for _, m in date_items)
        if len(date_items) >= 3:
            target_val = max(1, round(total_n * val_frac))
            target_test = max(1, round(total_n * test_frac))
            min_train_keep = max(1, int(round(total_n * max(0.5, train_frac * 0.7))))
            val_items, rem_items = _pick_subset_closest(
                date_items, target_val, max_keep_remaining=target_test + min_train_keep, rng=rng
            )
            test_items, train_items = _pick_subset_closest(
                rem_items, target_test, max_keep_remaining=min_train_keep, rng=rng
            )
        else:
            train_items, val_items, test_items = date_items, [], []

        for dest, chosen in (("train", train_items), ("val", val_items), ("test", test_items)):
            for d, members in chosen:
                split_dates[dest].add(d)
                for p in sorted(members, key=parse_frame_sort_key):
                    split_files[dest].append(str(p))
                    split_subtypes[dest][_read_header_subtype(p)] += 1

    # 2. Split non-dated ordered sequences into strictly contiguous chronological blocks
    for fam in ("nondated_3digit", "nondated_copy2", "nondated_2digit", "other"):
        members = sorted(by_family.get(fam, []), key=parse_frame_sort_key)
        n = len(members)
        if n == 0:
            continue
        if n < 3:
            alloc = [("train", members)]
        else:
            n_val = max(1, round(n * val_frac))
            n_test = max(1, round(n * test_frac))
            n_train = max(1, n - n_val - n_test)
            alloc = [
                ("train", members[:n_train]),
                ("val", members[n_train : n_train + n_val]),
                ("test", members[n_train + n_val :]),
            ]
        for dest, chunk in alloc:
            for p in chunk:
                split_files[dest].append(str(p))
                split_subtypes[dest][_read_header_subtype(p)] += 1

    for k in split_files:
        split_files[k] = sorted(split_files[k])

    payload = {
        "images_dir": str(Path(images_dir).resolve()),
        "seed": seed,
        "strict_date_split": True,
        "fractions": {"train": train_frac, "val": val_frac, "test": test_frac},
        "counts": {k: len(v) for k, v in split_files.items()},
        "subtypes": {k: dict(sorted(v.items())) for k, v in split_subtypes.items()},
        "date_groups": {k: sorted(v) for k, v in split_dates.items()},
        "splits": split_files,
    }
    splits_file.parent.mkdir(parents=True, exist_ok=True)
    with open(splits_file, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return payload


def group_into_sequences(
    image_paths: Sequence[str | Path],
    max_gap_sec: float = 86400.0,
) -> List[List[Path]]:
    """
    Partition paths (from a single split) into chronologically ordered sequences.

    For dated sequences, starts a new sequence whenever consecutive frames are separated
    by more than `max_gap_sec` (default 24h) so unrelated sessions are not linked.
    """
    by_family: Dict[str, List[Path]] = defaultdict(list)
    for p in image_paths:
        path = Path(p)
        by_family[classify_sequence_family(path)].append(path)

    sequences: List[List[Path]] = []
    for fam in ("dated_png", "dated_tiff", "nondated_3digit", "nondated_copy2", "nondated_2digit"):
        members = sorted(by_family.get(fam, []), key=parse_frame_sort_key)
        if not members:
            continue
        if fam.startswith("dated_"):
            cur_seq: List[Path] = [members[0]]
            prev_ts = parse_frame_sort_key(members[0])[1]
            for m in members[1:]:
                ts = parse_frame_sort_key(m)[1]
                if (ts - prev_ts) > max_gap_sec:
                    sequences.append(cur_seq)
                    cur_seq = [m]
                else:
                    cur_seq.append(m)
                prev_ts = ts
            sequences.append(cur_seq)
        else:
            sequences.append(members)

    for p in sorted(by_family.get("other", []), key=lambda x: x.name):
        sequences.append([p])

    return sequences


def build_stack_indices(
    seq_len: int,
    center_idx: int,
    stack_depth: int,
    stack_mode: str = "centered",
) -> Tuple[List[int], int]:
    """Return clamped frame indices of length `stack_depth` and target channel index."""
    if stack_depth < 1:
        raise ValueError(f"stack_depth must be >= 1, got {stack_depth}")
    if stack_depth == 1:
        return [center_idx], 0

    if stack_mode == "centered":
        if stack_depth % 2 != 1:
            raise ValueError(f"centered stack_mode requires odd stack_depth, got {stack_depth}")
        half = stack_depth // 2
        indices = [min(max(0, center_idx + d), seq_len - 1) for d in range(-half, half + 1)]
        return indices, half
    if stack_mode == "causal":
        indices = [
            min(max(0, center_idx + d), seq_len - 1)
            for d in range(-(stack_depth - 1), 1)
        ]
        return indices, stack_depth - 1
    raise ValueError(f"Unknown stack_mode: {stack_mode!r} (expected 'centered' or 'causal')")


def build_neighbor_lookup(
    image_paths: Sequence[str | Path],
    stack_depth: int,
    stack_mode: str = "centered",
) -> Dict[Path, Tuple[List[Path], int]]:
    """Map each resolved image Path in a split to (stack_paths_len_S, target_ch)."""
    lookup: Dict[Path, Tuple[List[Path], int]] = {}
    for seq in group_into_sequences(image_paths):
        seq_len = len(seq)
        for idx, p in enumerate(seq):
            idxs, target_ch = build_stack_indices(seq_len, idx, stack_depth, stack_mode)
            lookup[p.resolve()] = ([seq[i] for i in idxs], target_ch)
    return lookup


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
        if dmg_res.mean() > 0.98 and damaged.mean() < 0.95:
            dmg_res = dmg_f > 0.5
        keep_res = (~dmg_res).astype(np.float32)
        img_res = img_res * keep_res

    x_obs = torch.from_numpy(img_res).unsqueeze(0).unsqueeze(0)
    keep_t = torch.from_numpy(keep_res).unsqueeze(0).unsqueeze(0)
    return x_obs, keep_t


def build_25d_inference_tensors(
    norm_frames: Sequence["np.ndarray"],
    damaged_masks: Sequence["np.ndarray"],
    target_size: int = 256,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Build (1, S, target_size, target_size) observed & keep-mask tensors for a 2.5D stack."""
    x_parts, m_parts = [], []
    for norm2d, dmask in zip(norm_frames, damaged_masks):
        xo, km = resize_scarred_and_mask(norm2d, dmask, target_size=target_size)
        x_parts.append(xo)
        m_parts.append(km)
    return torch.cat(x_parts, dim=1), torch.cat(m_parts, dim=1)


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
    """Dataset of clean 2D or 2.5D temporal stacks normalized to [-1, 1] at model resolution."""

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        image_size: int = 256,
        train: bool = False,
        preload: bool = True,
        use_crop_aug: bool = True,
        stack_depth: int = 1,
        stack_mode: str = "centered",
    ) -> None:
        from scar import read_image

        self.paths = [Path(p) for p in image_paths]
        self.image_size = int(image_size)
        self.train = bool(train)
        self.use_crop_aug = bool(use_crop_aug)
        self.stack_depth = int(stack_depth)
        self.stack_mode = str(stack_mode)
        self._read_image = read_image
        self._cache: Optional[Dict[Path, "np.ndarray"]] = None

        lookup = build_neighbor_lookup(self.paths, self.stack_depth, self.stack_mode)
        self.samples: List[Tuple[List[Path], int]] = [
            lookup[p.resolve()] for p in self.paths
        ]

        if preload:
            unique_paths = sorted({p.resolve() for p in self.paths})
            self._cache = {p: self._load_and_prep(p) for p in unique_paths}

    def _load_and_prep(self, path: Path) -> "np.ndarray":
        arr = self._read_image(path)
        gray = to_grayscale_float(arr)
        norm, _, _ = normalize_to_model(gray, damaged_mask=None)
        return resize_clean_for_model(norm, self.image_size)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_stack(self, stack: "np.ndarray") -> "np.ndarray":
        # stack shape: (S, H, W) — apply identical spatial transforms to every slice
        if np.random.random() < 0.5:
            stack = stack[:, :, ::-1]
        if np.random.random() < 0.5:
            stack = stack[:, ::-1, :]
        k = int(np.random.randint(0, 4))
        if k:
            stack = np.rot90(stack, k, axes=(1, 2))
        if self.stack_mode == "centered" and stack.shape[0] > 1 and np.random.random() < 0.5:
            stack = stack[::-1]
        if self.use_crop_aug and np.random.random() < 0.5:
            from skimage.transform import resize

            S, H, W = stack.shape
            scale = float(np.random.uniform(0.85, 1.0))
            ch = max(16, int(round(H * scale)))
            cw = max(16, int(round(W * scale)))
            if ch < H and cw < W:
                y0 = int(np.random.randint(0, H - ch + 1))
                x0 = int(np.random.randint(0, W - cw + 1))
                cropped = stack[:, y0:y0 + ch, x0:x0 + cw]
                out = np.empty((S, H, W), dtype=np.float32)
                for s in range(S):
                    out[s] = resize(
                        cropped[s],
                        (H, W),
                        order=1,
                        preserve_range=True,
                        anti_aliasing=False,
                    ).astype(np.float32)
                stack = out
        return np.ascontiguousarray(stack, dtype=np.float32)

    def __getitem__(self, idx: int) -> "torch.Tensor":
        stack_paths, _ = self.samples[idx]
        frames = []
        for p in stack_paths:
            rp = p.resolve()
            if self._cache is not None:
                frames.append(self._cache[rp].copy())
            else:
                frames.append(self._load_and_prep(rp))
        stack = np.stack(frames, axis=0)
        if self.train:
            stack = self._augment_stack(stack)
        return torch.from_numpy(stack)


class GPUMicroscopyLoader:
    """
    GPU-resident dataloader that stores all normalized clean frames in VRAM and performs
    batched flips, 90-deg rotations, temporal reversals, and affine crops directly on GPU.
    """

    def __init__(
        self,
        image_paths: Sequence[str | Path],
        device: "torch.device",
        batch_size: int,
        image_size: int = 256,
        train: bool = False,
        drop_last: bool = False,
        use_crop_aug: bool = True,
        stack_depth: int = 1,
        stack_mode: str = "centered",
    ) -> None:
        from scar import read_image

        self.paths = [Path(p) for p in image_paths]
        self.device = device
        self.batch_size = min(int(batch_size), len(self.paths))
        self.image_size = int(image_size)
        self.train = bool(train)
        self.drop_last = bool(drop_last)
        self.use_crop_aug = bool(use_crop_aug)
        self.stack_depth = int(stack_depth)
        self.stack_mode = str(stack_mode)

        unique_paths = sorted({p.resolve() for p in self.paths})
        path_to_idx = {p: i for i, p in enumerate(unique_paths)}
        frames_np = np.empty((len(unique_paths), self.image_size, self.image_size), dtype=np.float32)
        for i, p in enumerate(unique_paths):
            gray = to_grayscale_float(read_image(p))
            norm, _, _ = normalize_to_model(gray, damaged_mask=None)
            frames_np[i] = resize_clean_for_model(norm, self.image_size)

        self.frames = torch.from_numpy(frames_np).to(device=self.device, dtype=torch.float32)

        lookup = build_neighbor_lookup(self.paths, self.stack_depth, self.stack_mode)
        idx_rows = [
            [path_to_idx[nb.resolve()] for nb in lookup[p.resolve()][0]]
            for p in self.paths
        ]
        self.stack_indices = torch.tensor(idx_rows, device=self.device, dtype=torch.long)
        self.n_samples = len(idx_rows)

    def __len__(self) -> int:
        if self.drop_last:
            return self.n_samples // self.batch_size
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    @torch.no_grad()
    def _augment_batch(self, batch: "torch.Tensor") -> "torch.Tensor":
        import torch.nn.functional as F

        B, S, H, W = batch.shape
        dev = batch.device

        # Synchronized per-sample horizontal & vertical flips
        h_mask = torch.rand(B, device=dev) < 0.5
        if h_mask.any():
            batch[h_mask] = torch.flip(batch[h_mask], dims=(-1,))

        v_mask = torch.rand(B, device=dev) < 0.5
        if v_mask.any():
            batch[v_mask] = torch.flip(batch[v_mask], dims=(-2,))

        # Per-sample 90-degree rotations
        ks = torch.randint(0, 4, (B,), device=dev)
        for k in (1, 2, 3):
            rmask = ks == k
            if rmask.any():
                batch[rmask] = torch.rot90(batch[rmask], k=k, dims=(-2, -1))

        # Temporal reversal symmetry for centered 2.5D stacks
        if self.stack_mode == "centered" and S > 1:
            t_mask = torch.rand(B, device=dev) < 0.5
            if t_mask.any():
                batch[t_mask] = torch.flip(batch[t_mask], dims=(1,))

        # Vectorized random crop & resize via affine_grid + grid_sample
        if self.use_crop_aug:
            do_crop = torch.rand(B, device=dev) < 0.5
            if do_crop.any():
                scales = torch.ones(B, device=dev, dtype=torch.float32)
                scales[do_crop] = torch.empty(
                    int(do_crop.sum().item()), device=dev, dtype=torch.float32
                ).uniform_(0.85, 1.0)
                max_shift = 1.0 - scales
                tx = (torch.rand(B, device=dev) * 2.0 - 1.0) * max_shift
                ty = (torch.rand(B, device=dev) * 2.0 - 1.0) * max_shift
                theta = torch.zeros((B, 2, 3), device=dev, dtype=torch.float32)
                theta[:, 0, 0] = scales
                theta[:, 1, 1] = scales
                theta[:, 0, 2] = tx
                theta[:, 1, 2] = ty
                grid = F.affine_grid(theta, batch.shape, align_corners=False)
                batch = F.grid_sample(
                    batch,
                    grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=False,
                ).clamp(-1.0, 1.0)

        return batch

    def __iter__(self):
        if self.train:
            perm = torch.randperm(self.n_samples, device=self.device)
        else:
            perm = torch.arange(self.n_samples, device=self.device)

        limit = (self.n_samples // self.batch_size) * self.batch_size if self.drop_last else self.n_samples
        for start in range(0, limit, self.batch_size):
            batch_idx = perm[start : start + self.batch_size]
            sel = self.stack_indices[batch_idx]  # (B, S)
            batch = self.frames[sel]             # (B, S, H, W)
            if self.train:
                batch = self._augment_batch(batch)
            yield batch
