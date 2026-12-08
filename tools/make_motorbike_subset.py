#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract the *China_MotorBike* part of RDD2022 China into a flat train/val pool.

Why this subset?  Counting the labels of the public 5-class RDD2022 China release
(China_Drone + China_MotorBike) shows that the China_MotorBike part alone contains

    1977 images / 4927 boxes  ->  D00 2678, D10 1096, D20 641, D40 235, Repair 277

which is exactly the class-wise distribution printed in Table III of
Khan et al., "Real-Time Road Damage Detection Using an Optimized YOLOv9s-Fusion"
(1976 images, 4926 labels: D00 2678, D10 1096, D20 641, D40 235, Repair 276).
The paper therefore used the China_MotorBike subset of RDD2022, and this script
reproduces that subset (the paper's 1976 vs. the release's 1977 images differ by one
image carrying a single Repair box, see `src/data_prep.py --drop-single-repair 1`).

Usage:
    python tools/make_motorbike_subset.py \
        --src data/local-input
        --dst data/raw/china_motorbike
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default="data/raw/china_motorbike")
    ap.add_argument("--prefix", default="China_MotorBike")
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    n = 0
    for split in ("train", "val", "test"):
        img_dir = src / "images" / split
        lbl_dir = src / "labels" / split
        if not img_dir.exists():
            continue
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS or not img.stem.startswith(args.prefix):
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                continue  # test split has no public labels
            shutil.copy2(img, dst / "images" / split / img.name)
            shutil.copy2(lbl, dst / "labels" / split / lbl.name)
            n += 1
    print(f"copied {n} image/label pairs ({args.prefix}) -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
