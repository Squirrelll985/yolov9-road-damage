#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate trained checkpoints on the val/test splits and store a metrics table.

For every run in ``runs/*/weights/best.pt`` this script records

    mAP50, mAP50-95, precision, recall, F1, per-class AP, per-class P/R/F1,
    optimal confidence threshold, number of predictions, inference latency

on both the validation and the held-out test split, so that the paper tables can be
rebuilt without touching the training logs.

Usage:
    python src/evaluate.py                       # all runs
    python src/evaluate.py --tags A0_yolov9s_baseline A4_yolov9s_fusion
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import common as C          # noqa: E402
from src.models import parser as P   # noqa: E402

P.patch()

from ultralytics import YOLO         # noqa: E402

DATA_YAML = C.CONFIGS / "data_rdd2022_china_motorbike_512.yaml"


def _scalar(x):
    try:
        return float(np.asarray(x).mean())
    except Exception:
        return float(x)


def eval_run(tag: str, splits=("val", "test"), imgsz: int = 512, device: str = "0") -> dict:
    best = C.RUNS / tag / "weights" / "best.pt"
    if not best.exists():
        return {"tag": tag, "error": "no best.pt"}
    model = YOLO(str(best))
    out = {"tag": tag, "weights": str(best), "imgsz": imgsz, "splits": {}}
    for split in splits:
        t0 = time.time()
        res = model.val(data=str(DATA_YAML), split=split, imgsz=imgsz, batch=8, device=device,
                        conf=0.001, iou=0.6, plots=True, save_json=False, verbose=False,
                        project=str(C.RESULTS / "val"), name=f"{tag}_{split}", exist_ok=True)
        box = res.box
        names = res.names if isinstance(res.names, dict) else dict(enumerate(res.names))
        entry = dict(
            mAP50=_scalar(box.map50), mAP50_95=_scalar(box.map), mp=_scalar(box.mp), mr=_scalar(box.mr),
            f1=_scalar(box.f1), map_per_class=[_scalar(v) for v in np.atleast_1d(box.ap50)],
            p_per_class=[_scalar(v) for v in np.atleast_1d(box.p)],
            r_per_class=[_scalar(v) for v in np.atleast_1d(box.r)],
            f1_per_class=[_scalar(v) for v in np.atleast_1d(box.f1)],
            names={str(k): v for k, v in names.items()},
            speed=dict((k, _scalar(v)) for k, v in res.speed.items()),
            seconds=round(time.time() - t0, 1),
        )
        # raw curves for the analysis figures (ultralytics exposes px/py/f1_curve here;
        # the confusion matrix is recomputed in src/analysis/figures.py because
        # DetMetrics does not expose it in 8.3.40)
        try:
            np.save(C.METRICS / f"px_{tag}_{split}.npy", np.asarray(box.px))
            np.save(C.METRICS / f"py_{tag}_{split}.npy", np.asarray(box.py))
            np.save(C.METRICS / f"f1c_{tag}_{split}.npy", np.asarray(box.f1_curve))
        except Exception as exc:
            C.log(f"could not dump curves for {tag} {split}: {exc}")
        # F1-optimal confidence threshold (per-class mean)
        try:
            px, py = np.asarray(box.px), np.asarray(box.py)
            f1_curve = 2 * py * px / (py + px + 1e-16)
            entry["f1_best_conf"] = float(np.asarray(box.f1_curve).mean(0).argmax() / 1000) if hasattr(box, "f1_curve") else None
            entry["f1_best_mean"] = float(f1_curve.mean(0).max())
        except Exception:
            pass
        out["splits"][split] = entry
        C.log(f"{tag} [{split}] mAP50={entry['mAP50']:.4f} mAP50-95={entry['mAP50_95']:.4f} "
              f"P={entry['mp']:.4f} R={entry['mr']:.4f} F1={entry['f1']:.4f}")
    C.write_json(C.METRICS / f"eval_{tag}.json", out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--device", default="0")
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    args = ap.parse_args()

    if args.tags:
        tags = args.tags
    else:
        tags = sorted(p.parent.parent.name for p in C.RUNS.glob("*/weights/best.pt"))
    C.log(f"evaluating {len(tags)} runs: {tags}")
    summary = {}
    for t in tags:
        r = eval_run(t, splits=tuple(args.splits), imgsz=args.imgsz, device=args.device)
        summary[t] = {s: {k: v for k, v in e.items() if k in
                          ("mAP50", "mAP50_95", "mp", "mr", "f1", "speed")}
                      for s, e in r.get("splits", {}).items()}
    C.write_json(C.METRICS / "eval_summary.json", summary)
    print(json.dumps(summary, indent=2)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
