"""Image loading, normalisation and on-the-fly masks.

Masks follow the starter kit convention: True / 1 = MISSING pixel.
If the starter kit's scar.py can be imported (pass its folder), masks are made with scar.make_mask,
so training sees exactly the damage types the organisers use. Otherwise a small built-in copy of
the scan-line masks is used (random_rows, regular_rows, sparse_rows, random_cols, regular_cols,
pixel_runs).
"""
from __future__ import annotations

import importlib.util
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

EXTS = (".tif", ".tiff", ".png", ".npy", ".jpg", ".jpeg", ".bmp")


# ----------------------------------------------------------------------------- I/O

def read_raw(path) -> np.ndarray:
    """Read an image file as stored (any dtype / channel layout)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".npy":
        return np.load(p)
    if ext in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(p)
    from PIL import Image
    return np.asarray(Image.open(p))


def match_layout(gray: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Give a 2-D result the channel layout of the original file, so evaluate.py can compare them.
    (H,W,3/4) colour files (often grey saved as RGB) get the grey value in every colour channel;
    an alpha channel is copied from the original."""
    if raw.ndim == 3 and raw.shape[-1] in (3, 4):
        out = raw.astype(np.float32).copy()
        out[..., :3] = gray[..., None]
        return out
    return gray


def read_image(path) -> np.ndarray:
    """Read any supported image as a 2-D float32 array (colour -> mean of RGB)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".npy":
        a = np.load(p)
    elif ext in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(p)
    else:
        from PIL import Image
        a = np.asarray(Image.open(p))
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 3:
        if a.shape[-1] in (3, 4):          # (H, W, C) colour, ignore alpha
            a = a[..., :3].mean(-1)
        elif a.shape[0] in (1, 3, 4):      # (C, H, W)
            a = a[:3].mean(0)
        else:                              # stack of channels / frames: take the first
            a = a[0]
    if a.ndim != 2:
        raise ValueError(f"{p.name}: cannot read as a 2-D image (shape {a.shape})")
    return a


def read_mask(path, shape=None) -> np.ndarray:
    """Read a starter-kit mask (white = missing) as bool, True = missing."""
    p = Path(path)
    m = np.load(p) if p.suffix.lower() == ".npy" else read_image(p)
    m = np.asarray(m)
    m = m.astype(bool) if m.dtype == bool else m > (m.max() / 2 if m.max() > 1 else 0.5)
    if shape is not None and m.shape != tuple(shape):
        raise ValueError(f"mask {p.name} is {m.shape}, image is {tuple(shape)}")
    return m


def write_float_tif(path, a):
    import tifffile
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.asarray(a, dtype=np.float32))


def list_images(folder, recursive=True):
    folder = Path(folder)
    it = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in EXTS and not p.name.startswith("."))


# ----------------------------------------------------------------------------- normalisation

NORM_CLIP = 10.0


def normalize(img: np.ndarray, missing: np.ndarray | None = None, q=(0.5, 99.5), clip=NORM_CLIP):
    """Map the MEASURED pixels to about [-1, 1] using robust percentiles.
    Only measured pixels are used, so the same rule works at test time. Returns (x, (lo, hi)).

    Guards against nearly flat measured regions (e.g. a crop of empty dish, or a 'cut' mask that
    leaves only background): there the percentile range can be a few counts of a 16-bit image, and
    the rest of the image would be scaled to +-100000, which overflows fp16 (--amp) and gives a
    NaN loss. So the range is at least 0.1 % of the value scale, and values are clipped to +-clip.
    (Measured pixels are copied back unchanged into every reconstruction, so clipping only
    affects what the network sees.)"""
    known = img[~missing] if missing is not None and (~missing).any() else img.ravel()
    known = known[np.isfinite(known)]
    if known.size == 0:
        lo, hi = 0.0, 1.0
    else:
        lo, hi = np.percentile(known, q)
        lo, hi = float(lo), float(hi)
        floor = max(1e-3 * max(abs(lo), abs(hi), float(known.max() - known.min())), 1e-12)
        if hi - lo < floor:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - floor / 2, mid + floor / 2
    lo, hi = float(lo), float(hi)
    if hi - lo < 1e-12:
        hi = lo + 1.0
    x = 2.0 * (img - lo) / (hi - lo) - 1.0
    x = np.nan_to_num(x, nan=0.0, posinf=clip, neginf=-clip)
    return np.clip(x, -clip, clip).astype(np.float32), (lo, hi)


def denormalize(x, stats):
    lo, hi = stats
    return (np.asarray(x) + 1.0) * 0.5 * (hi - lo) + lo


def std_to_units(std, stats):
    lo, hi = stats
    return np.asarray(std) * 0.5 * (hi - lo)


# ----------------------------------------------------------------------------- masks

def load_scar(starter_kit):
    """Import scar.py from the starter-kit folder. Returns the module or None."""
    if not starter_kit:
        return None
    p = Path(starter_kit) / "scar.py"
    if not p.exists():
        print(f"[masks] {p} not found, using built-in masks", file=sys.stderr)
        return None
    spec = importlib.util.spec_from_file_location("scar", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scar"] = mod
    spec.loader.exec_module(mod)
    return mod


def _rows(shape, idx, axis):
    m = np.zeros(shape, bool)
    if axis == 0:
        m[idx, :] = True
    else:
        m[:, idx] = True
    return m


def _builtin_mask(shape, name, p, rng):
    H, W = shape
    if name == "random_rows":
        return _rows(shape, rng.choice(H, int(round(H * p["fraction"])), replace=False), 0)
    if name == "random_cols":
        return _rows(shape, rng.choice(W, int(round(W * p["fraction"])), replace=False), 1)
    if name in ("regular_rows", "regular_cols"):
        axis = 0 if name == "regular_rows" else 1
        m = np.zeros(shape, bool)
        if axis == 0:
            m[p.get("offset", 0)::p["interval"], :] = True
        else:
            m[:, p.get("offset", 0)::p["interval"]] = True
        return ~m if p.get("keep_every") else m
    if name == "pixel_runs":
        m = np.zeros(shape, bool)
        horiz = p.get("direction", "horizontal") == "horizontal"
        n_lines, L = (H, W) if horiz else (W, H)
        lo, hi = p["length_range"]
        glo, ghi = p["gap_range"]
        for line in rng.choice(n_lines, int(round(n_lines * p["fraction_lines"])), replace=False):
            pos = int(rng.integers(0, ghi + 1))
            while pos < L:
                n = int(rng.integers(lo, hi + 1))
                if horiz:
                    m[line, pos:pos + n] = True
                else:
                    m[pos:pos + n, line] = True
                pos += n + int(rng.integers(glo, ghi + 1))
        return m
    raise KeyError(f"mask type {name!r} needs the starter kit's scar.py (--starter-kit)")


# parameter samplers. Same ranges as scar.SAMPLERS for the scan-line types, plus "sparse_rows":
# keep only every n-th row (the fast-scan / undersampling case: 50-75 % missing).
_SAMPLERS = {
    "random_rows": lambda g: ("random_rows", {"fraction": float(g.uniform(0.05, 0.5))}),
    "random_cols": lambda g: ("random_cols", {"fraction": float(g.uniform(0.05, 0.3))}),
    "regular_rows": lambda g: ("regular_rows", {"interval": int(g.integers(2, 8)), "offset": int(g.integers(0, 2))}),
    "regular_cols": lambda g: ("regular_cols", {"interval": int(g.integers(2, 8)), "offset": int(g.integers(0, 2))}),
    "sparse_rows": lambda g: ("regular_rows", {"interval": int(g.integers(2, 5)), "offset": int(g.integers(0, 2)),
                                               "keep_every": True}),
    "pixel_runs": lambda g: ("pixel_runs", {"fraction_lines": float(g.uniform(0.1, 0.8)),
                                            "length_range": (int(g.integers(2, 8)), int(g.integers(10, 25))),
                                            "gap_range": (int(g.integers(10, 30)), int(g.integers(40, 120))),
                                            "direction": "horizontal"}),
}

DEFAULT_POOL = "random_rows,regular_rows,sparse_rows,pixel_runs"


class MaskSampler:
    """Draws 1..k damage types from `pool` and returns their union (True = missing)."""

    def __init__(self, pool=DEFAULT_POOL, k=(1, 2), starter_kit=None, min_cov=0.05, max_cov=0.8):
        self.pool = [s.strip() for s in pool.split(",") if s.strip()] if isinstance(pool, str) else list(pool)
        self.k = k
        self.min_cov, self.max_cov = min_cov, max_cov
        self.scar = load_scar(starter_kit)
        if self.pool == ["all"]:            # every scar.py damage type (holes, blobs, cuts...) + sparse_rows
            if self.scar is None:
                raise KeyError("--mask-pool all needs the starter kit's scar.py (--starter-kit)")
            self.pool = sorted(self.scar.SAMPLERS) + ["sparse_rows"]
        for name in self.pool:
            if name not in _SAMPLERS and not (self.scar and name in self.scar.SAMPLERS):
                raise KeyError(f"unknown mask type {name!r}" + ("" if self.scar else " (or give --starter-kit)"))

    def specs(self, rng):
        n = int(rng.integers(self.k[0], self.k[1] + 1))
        names = rng.choice(self.pool, size=min(n, len(self.pool)), replace=False)
        out = []
        for nm in names:
            nm = str(nm)
            out.append(_SAMPLERS[nm](rng) if nm in _SAMPLERS else (nm, self.scar.SAMPLERS[nm](rng)))
        return out

    def __call__(self, shape, rng):
        m = None
        for _ in range(20):
            sp = self.specs(rng)
            if self.scar is not None:
                m = self.scar.make_mask(shape, sp, seed=int(rng.integers(2 ** 32)))
            else:
                m = np.zeros(shape, bool)
                for name, p in sp:
                    m |= _builtin_mask(shape, name, p, rng)
            if self.min_cov <= m.mean() <= self.max_cov:
                break
        return m


# ----------------------------------------------------------------------------- training data

# ----------------------------------------------------------------------------- time series (2.5D)

_STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})")


def frame_time(path):
    """Acquisition time from a file name like 2020-06-10_14-17-25__0155.gwy16bit.png, else None."""
    m = _STAMP.search(Path(path).name)
    if not m:
        return None
    return datetime(*map(int, m.groups())).timestamp()


def context_index(files, k=2, max_gap_min=60.0):
    """For every file, its k previous frames (newest first), or None where there is no such frame.
    Frames are ordered by the time stamp in the file name; a frame only counts as "previous" if it
    was taken at most max_gap_min minutes before the next one in the chain."""
    files = [Path(f) for f in files]
    timed = sorted((t, f) for f in files if (t := frame_time(f)) is not None)
    prev = {}
    for j, (t, f) in enumerate(timed):
        chain, tcur = [], t
        for jj in range(j - 1, j - 1 - k, -1):
            if jj < 0 or tcur - timed[jj][0] > max_gap_min * 60:
                break
            chain.append(timed[jj][1])
            tcur = timed[jj][0]
        prev[f] = chain + [None] * (k - len(chain))
    return {f: prev.get(f, [None] * k) for f in files}


def previous_frames(t, folder_files, k=2, max_gap_min=60.0):
    """The k frames in folder_files taken just before time t (newest first, None if missing)."""
    timed = sorted(((ft, f) for f in folder_files if (ft := frame_time(f)) is not None), reverse=True)
    chain, tcur = [], t
    for ft, f in timed:
        if len(chain) == k:
            break
        if ft >= tcur:
            continue
        if tcur - ft > max_gap_min * 60:
            break
        chain.append(f)
        tcur = ft
    return chain + [None] * (k - len(chain))


def context_channels(ctx_imgs, shape, stats, k):
    """Stack k context frames (normalised with the TARGET's stats) + k validity planes.
    Missing / wrong-size frames become zeros with validity 0. Returns (2k, H, W) float32."""
    out = np.zeros((2 * k, *shape), np.float32)
    lo, hi = stats
    for j in range(k):
        c = ctx_imgs[j] if j < len(ctx_imgs) else None
        if c is not None and c.shape == tuple(shape):
            out[j] = np.nan_to_num(2.0 * (c - lo) / (hi - lo) - 1.0)
            out[k + j] = 1.0
    return out


class InpaintDataset(Dataset):
    """Clean images -> (clean, mask, context) with a fresh random mask every time.

    context=k > 0 (2.5D): the k previous frames of the same time series are given, unmasked, as
    extra input channels (cropped and flipped together with the target). Where they do not exist
    (TIFFs without time stamps, first frames of a series) the channels are zero and flagged as
    missing, and with probability context_drop they are dropped on purpose, so one model also
    works in plain 2D.
    All images are held in memory (815 SICM images of 256x256 take about 200 MB).
    Images bigger than `size` are randomly cropped; smaller ones are reflect-padded.
    """

    def __init__(self, files, size=256, masks: MaskSampler | None = None, augment=True,
                 rot90=False, length=None, seed=0, context=0, context_drop=0.2, max_gap_min=60.0):
        files = [Path(f) for f in files]
        if not files:
            raise ValueError("no training images")
        self.files = files
        self.cache = {f: read_image(f) for f in files}
        self.imgs = [self.cache[f] for f in files]
        self.k = context
        self.ctx = context_index(files, context, max_gap_min) if context else {}
        self.context_drop = context_drop
        self.size = size
        self.masks = masks or MaskSampler()
        self.augment, self.rot90 = augment, rot90
        self.length = length or len(self.imgs)
        self.seed = seed

    def __len__(self):
        return self.length

    def frames_with_context(self):
        return sum(1 for f in self.files if self.k and self.ctx[f][0] is not None)

    def _window(self, shape, rng):
        s = self.size
        H, W = shape
        y = int(rng.integers(0, max(H, s) - s + 1))
        x = int(rng.integers(0, max(W, s) - s + 1))
        return y, x

    def _cut(self, a, y, x):
        s = self.size
        H, W = a.shape
        if H < s or W < s:
            a = np.pad(a, ((0, max(0, s - H)), (0, max(0, s - W))), mode="reflect")
        return a[y:y + s, x:x + s]

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, i, int(torch.randint(0, 2 ** 31, (1,)))))
        f = self.files[i % len(self.files)]
        full = self.cache[f]
        ctx_full = []
        if self.k:
            use = not (self.augment and rng.random() < self.context_drop)
            for p in self.ctx[f]:
                c = self.cache.get(p) if (use and p is not None) else None
                ctx_full.append(c if c is not None and c.shape == full.shape else None)
        y, x = self._window(full.shape, rng)
        stack = [full] + [c for c in ctx_full if c is not None]
        stack = [self._cut(a, y, x) for a in stack]
        if self.augment:
            fl_h, fl_v, tr = rng.random() < 0.5, rng.random() < 0.5, self.rot90 and rng.random() < 0.5
            stack = [a[:, ::-1] if fl_h else a for a in stack]
            stack = [a[::-1, :] if fl_v else a for a in stack]
            stack = [a.T if tr else a for a in stack]
        stack = [np.ascontiguousarray(a) for a in stack]
        a = stack[0]
        it = iter(stack[1:])
        ctx = [next(it) if c is not None else None for c in ctx_full]
        m = self.masks(a.shape, rng)
        xn, stats = normalize(a, m)
        extra = context_channels(ctx, a.shape, stats, self.k) if self.k else np.zeros((0, *a.shape), np.float32)
        return (torch.from_numpy(xn)[None], torch.from_numpy(m.astype(np.float32))[None],
                torch.from_numpy(extra))
