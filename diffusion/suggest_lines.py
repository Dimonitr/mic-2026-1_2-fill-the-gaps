#!/usr/bin/env python3
"""Use the std maps to choose which scan lines to measure (re-scan) next.

A line where the model is very unsure is worth measuring; a line it can fill confidently can be
skipped. This ranks the rows of each std map by their mean std and writes a CSV, plus a
suggested keep-mask for the next frame (white = skip) with a given scanning budget.

  python suggest_lines.py --std pred_test/std --budget 0.5 --out line_plan/

This is a simple starting point for the "which lines to skip next frame" part of the challenge
(it assumes the sample changes slowly between frames).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from fillgaps.data import EXTS, read_image


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--std", required=True, help="folder of std maps (from predict.py)")
    ap.add_argument("--budget", type=float, default=0.5, help="fraction of rows to scan in the next frame")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "next_masks").mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(q for q in Path(a.std).iterdir() if q.suffix.lower() in EXTS):
        s = read_image(p)
        row_u = s.mean(axis=1)
        H = len(row_u)
        n_scan = max(1, int(round(a.budget * H)))
        # scan the most uncertain rows; spread the rest evenly so no region goes unmeasured
        order = np.argsort(-row_u)
        scan = set(order[: n_scan // 2].tolist())
        rest = [r for r in range(H) if r not in scan]
        need = n_scan - len(scan)
        if need > 0 and rest:
            scan |= {rest[int(i)] for i in np.linspace(0, len(rest) - 1, need)}
        skip = np.ones_like(s, dtype=bool)
        skip[sorted(scan), :] = False
        Image.fromarray(skip.astype(np.uint8) * 255).save(out / "next_masks" / f"{p.stem}_mask.png")
        rows.append({"image": p.stem, "rows_scanned": len(scan), "rows_total": H,
                     "top10_uncertain_rows": " ".join(map(str, order[:10]))})
    with open(out / "line_plan.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images -> {out / 'line_plan.csv'} and {out / 'next_masks'}")


if __name__ == "__main__":
    main()
