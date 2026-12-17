#!/usr/bin/env python3
"""Split the clean master images into train / calib / test folders, so the test images are
never seen in training, as the challenge requires.

Images are split by GROUP, not one by one. Neighbouring frames of a time series look almost the
same, so a random per-image split would leak the test set into training. Groups (--group auto):
  - files whose name starts with a date (2020-06-10_14-17-25__0155...)  -> one group per day
  - files whose name starts with a number (012.gwy.tiff, 012.gwy (2).tiff) -> blocks of
    --block consecutive numbers (both versions of a number stay together)
  - anything else -> its own group
Use --group none for a plain per-image split.

  python prepare_splits.py --images Images/ --out data/ --calib-frac 0.1 --test-frac 0.1

Result: data/train/, data/calib/, data/test/ (copies of the files) and data/splits.json, which
also lists the groups in each split. Non-image files (Thumbs.db, notebooks) are ignored.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from fillgaps.data import list_images

DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
NUM = re.compile(r"^(\d+)")


def group_of(name: str, mode: str, block: int) -> str:
    if mode == "none":
        return name
    m = DATE.match(name)
    if m:
        return m.group(1)
    m = NUM.match(name)
    if m:
        b = int(m.group(1)) // block
        return f"num{b * block:04d}-{(b + 1) * block - 1:04d}"
    return name


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with all clean images (searched recursively)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--calib-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--group", choices=["auto", "none"], default="auto")
    ap.add_argument("--block", type=int, default=20, help="numbered files: consecutive numbers per group")
    ap.add_argument("--test-groups", help="comma-separated groups to force into test (e.g. 2020-06-16,2020-06-17)")
    ap.add_argument("--calib-groups", help="comma-separated groups to force into calib")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    files = list_images(a.images)
    if not files:
        raise SystemExit(f"no images found in {a.images}")
    root = Path(a.images)
    # files in different subfolders may share a name: prefix with the subfolder
    names = ["__".join(f.relative_to(root).parts) for f in files]
    groups = defaultdict(list)
    for i, f in enumerate(files):
        groups[group_of(f.name, a.group, a.block)].append(i)

    rng = np.random.default_rng(a.seed)
    order = [list(groups)[j] for j in rng.permutation(len(groups))]
    assign = {}
    for split, forced in (("test", a.test_groups), ("calib", a.calib_groups)):
        for gname in (forced or "").split(","):
            if gname.strip():
                if gname.strip() not in groups:
                    raise SystemExit(f"unknown group {gname!r}; groups are {sorted(groups)}")
                assign[gname.strip()] = split
    N = len(files)
    for split, frac in (("test", a.test_frac), ("calib", a.calib_frac)):
        target = max(1, int(round(N * frac)))
        have = sum(len(groups[g]) for g, s in assign.items() if s == split)
        for g in order:                    # fill with whole groups, skipping ones far too big
            if have >= target:
                break
            if g in assign or have + len(groups[g]) > 1.5 * target:
                continue
            assign[g] = split
            have += len(groups[g])
    for g in groups:
        assign.setdefault(g, "train")

    out = Path(a.out)
    # Copying into a folder that already holds images from an earlier run leaves stale files behind
    # (test frames ended up in train that way). Refuse instead of mixing splits.
    for split in ("train", "calib", "test"):
        if (out / split).is_dir() and any((out / split).iterdir()):
            raise SystemExit(f"{out / split} is not empty: remove {out}/train, calib and test first")
    record = {"seed": a.seed, "group_mode": a.group, "groups": {}}
    for split in ("train", "calib", "test"):
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        gs = sorted(g for g, s in assign.items() if s == split)
        ids = sorted(i for g in gs for i in groups[g])
        for i in ids:
            shutil.copy2(files[i], d / names[i])
        record[split] = [names[i] for i in ids]
        record["groups"][split] = gs
        print(f"{split:5s}: {len(ids):4d} images in {len(gs)} groups -> {d}")
    (out / "splits.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
