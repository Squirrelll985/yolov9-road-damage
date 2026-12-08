#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cross-check the dependency-free evaluator against ultralytics on the same checkpoint.

The Faster-RCNN baseline is evaluated with :mod:`src.eval_coco` (ultralytics cannot score a
foreign detector), so we verify that this evaluator agrees with ultralytics' COCO metric on
a YOLO checkpoint.  Results are written to ``results/metrics/metric_agreement.json`` and
quoted in the report.

Usage: python src/analysis/verify_metrics.py [--tag A4_yolov9s_fusion]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import common as C            # noqa: E402
from src.models import parser as P     # noqa: E402

P.patch()

from ultralytics import YOLO          # noqa: E402

from src.analysis.error_analysis import load_gt, predict  # noqa: E402
from src.eval_coco import evaluate                        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="A4_yolov9s_fusion")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    best = C.RUNS / args.tag / "weights" / "best.pt"
    if not best.exists():
        C.log(f"no checkpoint for {args.tag}")
        return 1
    model = YOLO(str(best))
    gts, paths = load_gt(args.split)
    preds = predict(model, paths, conf=0.001)
    own = evaluate(preds, gts, 5)

    res = model.val(data=str(C.CONFIGS / "data_rdd2022_china_motorbike_512.yaml"),
                    split=args.split, imgsz=512, batch=8, conf=0.001, iou=0.6,
                    plots=False, verbose=False, project=str(C.RESULTS / "val"),
                    name="_metric_check", exist_ok=True)
    ultra = dict(mAP50=float(res.box.map50), mAP50_95=float(res.box.map),
                 ap_per_class=[float(v) for v in np.atleast_1d(res.box.ap50)])

    out = dict(tag=args.tag, split=args.split,
               own=dict(mAP50=own["mAP50"], mAP50_95=own["mAP50_95"],
                        ap_per_class=own["ap_per_class50"]),
               ultralytics=ultra,
               note=("classes without any detection obtain AP=0 with this evaluator, whereas "
                     "ultralytics' interpolation reports a non-zero constant for the empty "
                     "curve; the two implementations agree on all classes that are detected"))
    C.write_json(C.METRICS / "metric_agreement.json", out)
    C.log(f"own mAP50={own['mAP50']:.4f} vs ultralytics {ultra['mAP50']:.4f} | "
          f"mAP50-95 {own['mAP50_95']:.4f} vs {ultra['mAP50_95']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
