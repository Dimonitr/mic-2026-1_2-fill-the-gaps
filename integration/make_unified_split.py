"""Build ONE split for flow matching and diffusion from the diffusion repo's data/splits.json.

The diffusion repo's split folders (data/train, data/calib, data/test) are NOT a clean copy of
data/splits.json: prepare_splits.py copies into existing folders without clearing them, so stale
files from earlier split runs remain (e.g. 54 of the 67 test frames of splits.json also sit in
data/train). The json lists themselves are disjoint. This script uses only the json lists and writes

  1. <diffusion>/data_clean/{train,calib,test}/   symlinks named exactly as in splits.json
                                                  (input for the diffusion train.py / scar.py / sweeps)
  2. restora_flow_1_2/splits_unified.json         our format: strict_date_split=true, absolute paths
                                                  to MIC_2026/Images, val = calib (for train_cond.py etc.)

    python integration/make_unified_split.py --diffusion-dir ../fillgaps-diffusion_for_Dima
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from config import IMAGES_DIR  # noqa: E402

PREFIX = "Images__"  # prepare_splits.py names files <zip folder>__<file name>


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diffusion-dir", required=True)
    ap.add_argument("--images", default=str(IMAGES_DIR))
    ap.add_argument("--out-json", default=str(REPO / "splits_unified.json"))
    ap.add_argument("--out-dirname", default="data_clean")
    a = ap.parse_args()

    D, images = Path(a.diffusion_dir).resolve(), Path(a.images).resolve()
    s = json.load(open(D / "data/splits.json"))
    names = {k: list(s[k]) for k in ("train", "calib", "test")}
    sets = {k: set(v) for k, v in names.items()}
    for x, y in (("train", "calib"), ("train", "test"), ("calib", "test")):
        if sets[x] & sets[y]:
            raise SystemExit(f"splits.json itself overlaps: {x} & {y}: {sorted(sets[x] & sets[y])[:5]}")

    src = {}
    for k, lst in names.items():
        for n in lst:
            p = images / (n[len(PREFIX):] if n.startswith(PREFIX) else n)
            if not p.exists():
                raise SystemExit(f"{n}: not found as {p}")
            src[n] = p

    out_root = D / a.out_dirname
    for k, lst in names.items():
        d = out_root / k
        d.mkdir(parents=True, exist_ok=True)
        stale = [f for f in d.iterdir() if f.name not in sets[k]]
        for f in stale:  # only our own symlinks can be here; refuse to touch real files
            if not f.is_symlink():
                raise SystemExit(f"{f} is not a symlink made by this script; remove {d} by hand")
            f.unlink()
        for n in lst:
            link = d / n
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src[n])
        print(f"{d}: {len(lst)} links")

    counts = {"train": len(names["train"]), "val": len(names["calib"]), "test": len(names["test"])}
    payload = {"images_dir": str(images), "seed": s.get("seed"), "strict_date_split": True,
               "counts": counts,  # train.py prints splits_data["counts"]
               "source": str(D / "data/splits.json"),
               "note": "train/val/test = diffusion splits.json train/calib/test (unified comparison)",
               "groups": s.get("groups"),
               "splits": {"train": [str(src[n]) for n in names["train"]],
                          "val": [str(src[n]) for n in names["calib"]],
                          "test": [str(src[n]) for n in names["test"]]}}
    json.dump(payload, open(a.out_json, "w"), indent=2)
    print(f"{a.out_json}: train {len(names['train'])} / val {len(names['calib'])} / test {len(names['test'])}")


if __name__ == "__main__":
    main()
