#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A dependency-free COCO-style AP evaluator.

ultralytics' validator only evaluates its own models.  The Faster-RCNN baseline is a
``torchvision`` model, so this module implements the same metric (VOC-style 101-point
interpolated AP, IoU 0.5:0.95 in steps of 0.05, per-class then averaged) from the raw
predictions.  ``src/analysis/verify_metrics.py`` cross-checks it against ultralytics on the
same YOLO detections, which is how we know the two implementations agree.

Prediction / ground-truth format (one list entry per image):
    pred: list[(cls:int, x1, y1, x2, y2, score:float)]
    gt  : list[(cls:int, x1, y1, x2, y2)]
"""
from __future__ import annotations

import numpy as np

IOU_THRS = np.arange(0.5, 1.0, 0.05)


def box_iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros((0,))
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a1 = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    a2 = np.clip((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-9, None)
    return inter / (a1 + a2 - inter + 1e-9)


def _ap_101(recall, precision, style: str = "ultralytics"):
    """101-point interpolated average precision.

    `style="ultralytics"` reproduces the convention used by the YOLO validator (and
    therefore by every number in the paper): the interpolated curve is anchored at
    precision 1.0 for recall 0 and integrated with the trapezoid rule.  `style="coco"`
    follows the reference pycocotools implementation (precision anchored at 0).  The
    ultralytics convention is used by default so the Faster-RCNN numbers are directly
    comparable with the YOLO numbers of the paper tables.
    """
    mrec = np.concatenate(([0.0], recall, [1.0]))
    start = 1.0 if style == "ultralytics" else 0.0
    mpre = np.concatenate(([start], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    grid = np.linspace(0, 1, 101)
    values = np.interp(grid, mrec, mpre)
    if style == "ultralytics" and hasattr(np, "trapezoid"):
        return float(np.trapezoid(values, grid))
    return float(np.mean(values))


def evaluate(preds, gts, n_classes: int, iou_thrs=IOU_THRS, max_det: int = 300,
             style: str = "ultralytics") -> dict:
    """Return {'mAP50':, 'mAP50_95':, 'ap_per_class50': [...], 'ap50_95_per_class': [...]}}"""
    per_iou = np.zeros((len(iou_thrs), n_classes))
    for ti, thr in enumerate(iou_thrs):
        for c in range(n_classes):
            scores, tps, n_gt = [], [], 0
            for pr, gt in zip(preds, gts):
                gt_c = np.array([g[1:] for g in gt if g[0] == c], dtype=np.float32).reshape(-1, 4)
                n_gt += len(gt_c)
                pr_c = [p for p in pr if p[0] == c]
                pr_c.sort(key=lambda p: -p[5])
                pr_c = pr_c[:max_det]
                if not pr_c:
                    continue
                used = np.zeros(len(gt_c), dtype=bool)
                for p in pr_c:
                    ious = box_iou(np.asarray(p[1:5], dtype=np.float32), gt_c)
                    best, bi = (0.0, -1)
                    if len(ious):
                        bi = int(np.argmax(ious))
                        best = float(ious[bi])
                    if best >= thr and bi >= 0 and not used[bi]:
                        used[bi] = True
                        tps.append(1.0)
                    else:
                        tps.append(0.0)
                    scores.append(p[5])
            if n_gt == 0:
                per_iou[ti, c] = np.nan
                continue
            if not tps:
                per_iou[ti, c] = 0.0
                continue
            order = np.argsort(-np.asarray(scores))
            tp = np.asarray(tps)[order]
            ctp = np.cumsum(tp)
            cfp = np.cumsum(1.0 - tp)
            recall = ctp / (n_gt + 1e-9)
            precision = ctp / (ctp + cfp + 1e-9)
            per_iou[ti, c] = _ap_101(recall, precision, style)

    ap50 = per_iou[0]
    out = {
        "mAP50": float(np.nanmean(ap50)),
        "mAP50_95": float(np.nanmean(per_iou)),
        "ap_per_class50": [float(x) if not np.isnan(x) else None for x in ap50],
        "ap50_95_per_class": [float(np.nanmean(per_iou[:, c])) for c in range(n_classes)],
    }
    return out


def pr_curve(preds, gts, n_classes: int, cls: int, iou_thr: float = 0.5):
    """Precision/recall arrays for one class (for plots)."""
    scores, tps, n_gt = [], [], 0
    for pr, gt in zip(preds, gts):
        gt_c = np.array([g[1:] for g in gt if g[0] == cls], dtype=np.float32).reshape(-1, 4)
        n_gt += len(gt_c)
        pr_c = sorted([p for p in pr if p[0] == cls], key=lambda p: -p[5])
        used = np.zeros(len(gt_c), dtype=bool)
        for p in pr_c:
            ious = box_iou(np.asarray(p[1:5], dtype=np.float32), gt_c)
            bi = int(np.argmax(ious)) if len(ious) else -1
            if bi >= 0 and ious[bi] >= iou_thr and not used[bi]:
                used[bi] = True
                tps.append(1.0)
            else:
                tps.append(0.0)
            scores.append(p[5])
    if not tps or n_gt == 0:
        return np.array([0.0]), np.array([1.0])
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(tps)[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    return ctp / (n_gt + 1e-9), ctp / (ctp + cfp + 1e-9)
