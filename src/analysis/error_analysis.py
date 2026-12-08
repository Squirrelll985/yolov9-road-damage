#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Error analysis on the held-out test split.

Two jobs:
1. **Metric cross-check** - recompute mAP50 / mAP50-95 for a YOLO checkpoint with the
   dependency-free evaluator in :mod:`src.eval_coco` and compare it to ultralytics'
   validator.  This validates the evaluator used for the Faster-RCNN baseline.
2. **Size-bucket AP** - the paper motivates multi-scale fusion with thin/small cracks, so
   we report AP50 separately for small (<32^2 px), medium and large objects, plus the
   detection rate as a function of object size.

Usage: python src/analysis/error_analysis.py [--tags A0_yolov9s_baseline A4_yolov9s_fusion]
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

import torch                          # noqa: E402
from ultralytics import YOLO          # noqa: E402

from src.eval_coco import box_iou, evaluate  # noqa: E402

plt = C.setup_matplotlib()
ROOT = C.DATA_PROC / "rdd2022_china_motorbike_512"
CLASSES = ["D00", "D10", "D20", "D40", "Repair"]


def load_gt(split: str):
    gts, paths = [], []
    for lbl in sorted((ROOT / "labels" / split).glob("*.txt")):
        boxes = []
        for line in lbl.read_text().splitlines():
            t = line.split()
            if len(t) < 5:
                continue
            c, x, y, bw, bh = int(t[0]), *map(float, t[1:5])
            boxes.append((c, (x - bw / 2) * 512, (y - bh / 2) * 512,
                          (x + bw / 2) * 512, (y + bh / 2) * 512))
        gts.append(boxes)
        paths.append(ROOT / "images" / split / f"{lbl.stem}.jpg")
    return gts, paths


def predict(model, paths, conf=0.001, imgsz=512):
    preds = []
    for p in paths:
        img = C.imread_u(p)
        r = model.predict(img, imgsz=imgsz, conf=conf, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            preds.append([])
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        cf = r.boxes.conf.cpu().numpy()
        preds.append([(int(c), *b.tolist(), float(s)) for b, c, s in zip(xyxy, cls, cf)])
    return preds


def predict_tag(tag: str, split: str = "test", conf: float = 0.001, iou: float = 0.6,
               cache: bool = True):
    """Predictions of one trained checkpoint, cached as JSON in `_work`."""
    import json

    cache_path = C.WORK / f"preds_{tag}_{split}.json"
    if cache and cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    from ultralytics import YOLO

    gts, paths = load_gt(split)
    model = YOLO(str(C.RUNS / tag / "weights" / "best.pt"))
    preds = predict(model, paths, conf=conf)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(preds, f)
    return preds


def compute_confusion(preds, gts, nc: int, conf: float = 0.25, iou_thr: float = 0.45):
    """Detection confusion matrix (rows = predicted, cols = true, last = background).

    Follows ultralytics' convention: predictions above conf are matched to the
    ground-truth box with the highest IoU >= iou_thr; unmatched predictions go to the
    background column and unmatched ground truth to the background row.
    """
    cm = np.zeros((nc + 1, nc + 1), dtype=int)
    for pr, gt in zip(preds, gts):
        gt_arr = np.array([g[1:] for g in gt], dtype=np.float32).reshape(-1, 4)
        gt_cls = np.array([g[0] for g in gt], dtype=int)
        matched = np.zeros(len(gt_arr), dtype=bool)
        for p in sorted([p for p in pr if p[5] >= conf], key=lambda x: -x[5]):
            ious = box_iou(np.asarray(p[1:5], dtype=np.float32), gt_arr)
            if len(ious) and ious.max() >= iou_thr:
                j = int(ious.argmax())
                if not matched[j]:
                    matched[j] = True
                    cm[int(p[0]), int(gt_cls[j])] += 1
                else:
                    cm[int(p[0]), nc] += 1
            else:
                cm[int(p[0]), nc] += 1
        for j in np.where(~matched)[0]:
            cm[nc, int(gt_cls[j])] += 1
    return cm


def ap_by_size(preds, gts, bins=((0, 32), (32, 96), (96, 10**6))):
    """AP50 computed separately for objects whose sqrt(area) falls in each bucket."""
    out = {}
    for lo, hi in bins:
        p_b, g_b = [], []
        for pr, gt in zip(preds, gts):
            keep_gt = [g for g in gt if lo <= np.sqrt((g[3] - g[1]) * (g[4] - g[2])) < hi]
            ids = {id(g) for g in keep_gt}
            g_b.append(keep_gt)
            p_b.append([p for p in pr
                        if any(not (p[3] < g[1] or p[1] > g[3] or p[4] < g[2] or p[2] > g[4])
                               for g in keep_gt)] if keep_gt else [])
            del ids
        m = evaluate(p_b, g_b, len(CLASSES))
        out[f"{lo}-{hi if hi < 1e6 else 'inf'}"] = dict(mAP50=m["mAP50"], n_gt=sum(len(g) for g in g_b))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["A0_yolov9s_baseline", "A4_yolov9s_fusion"])
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    gts, paths = load_gt(args.split)
    results = {}
    for tag in args.tags:
        best = C.RUNS / tag / "weights" / "best.pt"
        if not best.exists():
            C.log(f"skip {tag} (no checkpoint)")
            continue
        model = YOLO(str(best))
        preds = predict(model, paths)
        m = evaluate(preds, gts, len(CLASSES))
        ultra = (C.read_json(C.METRICS / f"eval_{tag}.json") or {}).get("splits", {}).get(args.split, {})
        results[tag] = dict(
            own=m,
            ultralytics=dict(mAP50=ultra.get("mAP50"), mAP50_95=ultra.get("mAP50_95")),
            delta=dict(mAP50=(m["mAP50"] - ultra.get("mAP50", np.nan)) if ultra else None,
                       mAP50_95=(m["mAP50_95"] - ultra.get("mAP50_95", np.nan)) if ultra else None),
            by_size=ap_by_size(preds, gts),
            pr=dict(px=None),
        )
        C.log(f"{tag}: own mAP50={m['mAP50']:.4f} mAP50-95={m['mAP50_95']:.4f} | "
              f"ultralytics mAP50={ultra.get('mAP50')} mAP50-95={ultra.get('mAP50_95')}")
        C.log("  by size: " + ", ".join(f"{k}: {v['mAP50']*100:.1f} (n={v['n_gt']})"
                                        for k, v in results[tag]["by_size"].items()))

    C.write_json(C.METRICS / "error_analysis.json", results)

    # figure: AP50 vs object size bucket for the compared models
    if results:
        buckets = list(next(iter(results.values()))["by_size"].keys())
        fig, ax = plt.subplots(figsize=(6.6, 4.0))
        x = np.arange(len(buckets))
        w = 0.8 / len(results)
        for i, (tag, r) in enumerate(results.items()):
            vals = [r["by_size"][b]["mAP50"] * 100 for b in buckets]
            ax.bar(x + (i - (len(results) - 1) / 2) * w, vals, w, label=tag)
            for xi, v in zip(x, vals):
                ax.text(xi + (i - (len(results) - 1) / 2) * w, v + 0.6, f"{v:.1f}",
                        ha="center", fontsize=7)
        ax.set_xticks(x, [b.replace("-", "–") + " px" for b in buckets])
        ax.set_xlabel(r"object size $\sqrt{w\cdot h}$")
        ax.set_ylabel("mAP50 (%)")
        ax.set_title("Accuracy vs. object size (test split)")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(C.FIGURES / "fig16_size_ap.png", dpi=300)
        plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
