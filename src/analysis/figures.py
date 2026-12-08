#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""All data-driven figures of the reproduction (paper Figs. 2, 4-11).

Everything is regenerated from artefacts in ``results/`` so the figures stay in sync with
the tables: training curves come from ``runs/*/results.csv``, metrics from
``results/metrics/eval_*.json``, curves/confusion matrices from the ``.npy`` dumps written
by ``src/evaluate.py``, and qualitative panels from fresh predictions of the checkpoints.

Usage:
    python src/analysis/figures.py [--tags A0_yolov9s_baseline A4_yolov9s_fusion]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import common as C            # noqa: E402
from src.models import parser as P     # noqa: E402

P.patch()

import torch                          # noqa: E402
import torch.nn.functional as F       # noqa: E402

plt = C.setup_matplotlib()
F_DIR = C.FIGURES
F_DIR.mkdir(parents=True, exist_ok=True)

CLASS_COLORS = {
    "D00": "#2E5EAA", "D10": "#D1495B", "D20": "#00798C", "D40": "#EDAE49", "Repair": "#6A4C93",
}
CLASS_NAMES = ["D00", "D10", "D20", "D40", "Repair"]


# ---------------------------------------------------------------------------------------
def load_curves(tag: str) -> dict:
    p = C.RUNS / tag / "results.csv"
    if not p.exists():
        return {}
    data: dict[str, list[float]] = {}
    with open(p, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                k = k.strip()
                if v in ("", None):
                    continue
                data.setdefault(k, []).append(float(v))
    return data


def smooth(y, w=5):
    y = np.asarray(y, dtype=float)
    if len(y) < w:
        return y
    k = np.ones(w) / w
    pad = np.r_[np.full(w // 2, y[0]), y, np.full(w // 2, y[-1])]
    return np.convolve(pad, k, mode="valid")[: len(y)]


# ---------------------------------------------------------------------------------------
# Fig. 2 : dataset samples + class distribution
# ---------------------------------------------------------------------------------------
def fig_dataset(tag_dir: Path | None = None) -> None:
    root = tag_dir or (C.DATA_PROC / "rdd2022_china_motorbike_512")
    imgs = sorted((root / "images" / "test").glob("*.jpg"))[:8]
    if not imgs:
        return
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
    for ax, p in zip(axes.ravel(), imgs):
        im = C.imread_u(p)[:, :, ::-1]
        ax.imshow(im)
        lbl = root / "labels" / "test" / (p.stem + ".txt")
        h, w = im.shape[:2]
        for line in lbl.read_text().splitlines():
            t = line.split()
            if len(t) < 5:
                continue
            ci, x, y, bw, bh = int(t[0]), *map(float, t[1:5])
            name = CLASS_NAMES[ci] if ci < len(CLASS_NAMES) else f"C{ci}"
            x1, y1 = (x - bw / 2) * w, (y - bh / 2) * h
            ax.add_patch(plt.Rectangle((x1, y1), bw * w, bh * h, fill=False, lw=1.6,
                                       edgecolor=CLASS_COLORS.get(name, "w")))
            ax.text(x1 + 2, y1 + 10, name, color="w", fontsize=7, weight="bold",
                    bbox=dict(fc=CLASS_COLORS.get(name, "k"), ec="none", pad=1.2, alpha=0.9))
        ax.set_title(p.stem, fontsize=8)
        ax.axis("off")
    fig.suptitle("RDD2022 China (China_MotorBike) after the paper's 512x512 preprocessing",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig02_dataset_samples.png")
    plt.close(fig)


def fig_class_distribution() -> None:
    stats = C.read_json(next(iter(sorted(C.METRICS.glob("dataset_stats_*.json"))), None) or "",
                        default={})
    if not stats:
        return
    classes = stats["classes"]
    splits = stats["per_split"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(classes))
    w = 0.26
    for i, (sp, alpha) in enumerate((("train", 1.0), ("val", 0.75), ("test", 0.55))):
        vals = [splits[sp].get(c, 0) for c in classes]
        ax1.bar(x + (i - 1) * w, vals, w, label=sp, alpha=alpha)
    ax1.set_xticks(x, classes)
    ax1.set_ylabel("annotated instances")
    ax1.set_title("(a) Class-wise distribution (paper Table III)")
    ax1.legend(frameon=False)
    paper = [C.PAPER_TABLE3["labels"].get(c, 0) for c in classes]
    ours = [stats["per_class_total"].get(c, 0) for c in classes]
    ax2.bar(x - 0.2, paper, 0.4, label="paper")
    ax2.bar(x + 0.2, ours, 0.4, label="reproduced")
    ax2.set_xticks(x, classes)
    ax2.set_title("(b) Paper vs. reproduced label totals")
    ax2.set_ylabel("instances")
    ax2.legend(frameon=False)
    for i, (a, b) in enumerate(zip(paper, ours)):
        ax2.text(i, max(a, b) + 30, f"{b/a:.3f}" if a else "", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig03_class_distribution.png")
    plt.close(fig)


def fig_box_stats() -> None:
    root = C.DATA_PROC / "rdd2022_china_motorbike_512"
    areas = {c: [] for c in CLASS_NAMES}
    for split in ("train", "val", "test"):
        for lbl in (root / "labels" / split).glob("*.txt"):
            for line in lbl.read_text().splitlines():
                t = line.split()
                if len(t) < 5:
                    continue
                ci = int(t[0]); bw, bh = float(t[3]), float(t[4])
                if ci < len(CLASS_NAMES):
                    areas[CLASS_NAMES[ci]].append(np.sqrt(max(bw * bh, 1e-9)) * 512)
    if not areas["D00"]:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    bins = np.linspace(0, 300, 40)
    for c, v in areas.items():
        if v:
            ax.hist(v, bins=bins, histtype="step", lw=1.6, label=f"{c} (n={len(v)})",
                    color=CLASS_COLORS[c])
    ax.set_xlabel("object size  $\\sqrt{w\\cdot h}$  (pixels at 512)")
    ax.set_ylabel("count")
    ax.set_title("Ground-truth object size distribution")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig04_object_sizes.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Fig. 5 : training / validation curves
# ---------------------------------------------------------------------------------------
def fig_training_curves(tags=("A0_yolov9s_baseline", "A4_yolov9s_fusion")) -> None:
    curves = {t: load_curves(t) for t in tags}
    curves = {k: v for k, v in curves.items() if v}
    if not curves:
        return
    colors = ["#2E5EAA", "#D1495B", "#00798C", "#EDAE49"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    pairs = [("train/box_loss", "val/box_loss", "box loss"),
             ("train/cls_loss", "val/cls_loss", "classification loss"),
             ("train/dfl_loss", "val/dfl_loss", "DFL loss")]
    for ax, (tr, va, name) in zip(axes.ravel()[:3], pairs):
        for k, (tag, cv) in enumerate(curves.items()):
            c = colors[k % len(colors)]
            ep = cv["epoch"]
            if tr in cv:
                ax.plot(ep, smooth(cv[tr]), lw=0.9, alpha=0.45, color=c)
            if va in cv:
                ax.plot(ep, smooth(cv[va]), lw=2.0, color=c,
                        label=f"{RUN_LABELS.get(tag, tag)} (val)")
        ax.set_xlabel("epoch")
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.legend(frameon=False, fontsize=7)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color="#555555", lw=0.9, alpha=0.5, label="thin = train"),
               Line2D([], [], color="#555555", lw=2.0, label="thick = val")]
    for k, tag in enumerate(curves):
        handles.append(Line2D([], [], color=colors[k % len(colors)], lw=2.0,
                              label=RUN_LABELS.get(tag, tag)))
    ax = axes.ravel()[3]
    for k, (tag, cv) in enumerate(curves.items()):
        c = colors[k % len(colors)]
        ep = cv["epoch"]
        ax.plot(ep, smooth(cv["metrics/mAP50(B)"], 3), lw=2.0, color=c, label=f"{tag} mAP50")
        ax.plot(ep, smooth(cv["metrics/mAP50-95(B)"], 3), lw=1.4, ls="--", color=c,
                label=f"{tag} mAP50-95")
    ax.set_xlabel("epoch")
    ax.set_ylabel("mAP")
    ax.set_title("validation mAP")
    ax.legend(frameon=False, fontsize=7)
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("Training dynamics: loss (left) and validation mAP (right)", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(F_DIR / "fig05_training_curves.png")
    plt.close(fig)


def fig_lr_curve(tags=("A0_yolov9s_baseline", "A4_yolov9s_fusion")) -> None:
    curves = {t: load_curves(t) for t in tags}
    curves = {k: v for k, v in curves.items() if v}
    if not curves:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for tag, cv in curves.items():
        ax1.plot(cv["epoch"], cv["lr/pg1"], lw=1.8, label=tag)
    ax1.set_yscale("log")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("learning rate (weight groups)")
    ax1.set_title("(a) Learning-rate schedules")
    ax1.legend(frameon=False, fontsize=8)
    for tag, cv in curves.items():
        ax2.plot(cv["epoch"], smooth(cv["metrics/mAP50-95(B)"], 3), lw=1.8, label=tag)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("mAP50-95")
    ax2.set_title("(b) Validation mAP50-95")
    ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig06_lr_schedule.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Fig. 9-10 : per-class AP + PR curves
# ---------------------------------------------------------------------------------------
RUN_LABELS = {
    "A0_yolov9s_baseline": "YOLOv9s (baseline)",
    "A1_yolov9s_arch": "+RepNCSPELAN/AConv",
    "A2_arch_dynamic_opt": "+AGC/Lookahead",
    "A3_arch_dynamic_advanced_aug": "+advanced aug",
    "A4_yolov9s_fusion": "YOLOv9s-Fusion",
    "C1_yolov8n": "YOLOv8n",
    "C2_yolov5su": "YOLOv5s",
    "C3_yolo_lrdd": "YOLO-LRDD",
    "C4_yolov8_pd": "YOLOv8-PD",
}


def _eval(tag, split="test"):
    d = C.read_json(C.METRICS / f"eval_{tag}.json")
    return (d or {}).get("splits", {}).get(split)


def fig_ablation() -> None:
    order = ["A0_yolov9s_baseline", "A1_yolov9s_arch", "A2_arch_dynamic_opt",
             "A3_arch_dynamic_advanced_aug", "A4_yolov9s_fusion"]
    labels, m50, m95 = [], [], []
    for t in order:
        e = _eval(t)
        if not e:
            continue
        labels.append(RUN_LABELS[t])
        m50.append(e["mAP50"] * 100)
        m95.append(e["mAP50_95"] * 100)
    if not m50:
        return
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    x = np.arange(len(labels))
    b1 = ax.bar(x - 0.19, m50, 0.38, label="mAP50", color="#2E5EAA")
    b2 = ax.bar(x + 0.19, m95, 0.38, label="mAP50-95", color="#EDAE49")
    for xi, (a, b) in enumerate(zip(m50, m95)):
        ax.text(xi - 0.19, a + 0.8, f"{a:.1f}", ha="center", fontsize=8)
        ax.text(xi + 0.19, b + 0.8, f"{b:.1f}", ha="center", fontsize=8)
    for xi in range(1, len(labels)):
        ax.annotate(f"+{m50[xi]-m50[xi-1]:.1f}", xy=(xi - 0.19, (m50[xi] + m50[xi - 1]) / 2),
                    ha="center", fontsize=7, color="#444")
    ax.set_xticks(x, labels, rotation=12, ha="right", fontsize=8)
    ax.set_ylabel("mAP (%)")
    ax.set_ylim(0, max(m50) * 1.18 + 2)
    ax.set_title("Ablation: incremental contribution of each ingredient (test split)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig07_ablation.png")
    plt.close(fig)


def fig_comparison() -> None:
    order = ["C2_yolov5su", "C3_yolo_lrdd", "C1_yolov8n", "C4_yolov8_pd",
             "A0_yolov9s_baseline", "A4_yolov9s_fusion"]
    labels, m50, m95, gflops, params = [], [], [], [], []
    bench = C.read_json(C.METRICS / "benchmark.json", default={}) or {}
    for t in order:
        e = _eval(t)
        if not e:
            continue
        labels.append(RUN_LABELS[t])
        m50.append(e["mAP50"] * 100)
        m95.append(e["mAP50_95"] * 100)
        b = bench.get(t, {})
        gflops.append(b.get("gflops_512") or np.nan)
        params.append(b.get("params_m") or np.nan)
    if not m50:
        return
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(len(labels))
    ax[0].bar(x - 0.19, m50, 0.38, label="mAP50", color="#2E5EAA")
    ax[0].bar(x + 0.19, m95, 0.38, label="mAP50-95", color="#EDAE49")
    for xi, (a, b) in enumerate(zip(m50, m95)):
        ax[0].text(xi - 0.19, a + 0.8, f"{a:.1f}", ha="center", fontsize=7)
        ax[0].text(xi + 0.19, b + 0.8, f"{b:.1f}", ha="center", fontsize=7)
    ax[0].set_xticks(x, labels, rotation=18, ha="right", fontsize=8)
    ax[0].set_ylabel("mAP (%)")
    ax[0].set_title("(a) Detection accuracy")
    ax[0].legend(frameon=False, fontsize=8)
    for xi, (g, p, m) in enumerate(zip(gflops, params, m50)):
        ax[1].scatter(g, m, s=60, zorder=3)
        ax[1].annotate(f"{labels[xi]}\n{m:.1f}%", (g, m), fontsize=6.5,
                       textcoords="offset points", xytext=(4, 4))
    ax[1].set_xlabel("GFLOPs @512")
    ax[1].set_ylabel("mAP50 (%)")
    ax[1].set_title("(b) Accuracy vs. compute")
    fig.tight_layout()
    fig.savefig(F_DIR / "fig08_comparison.png")
    plt.close(fig)


def fig_per_class(tags=("A0_yolov9s_baseline", "A4_yolov9s_fusion")) -> None:
    evals = {t: _eval(t) for t in tags}
    evals = {k: v for k, v in evals.items() if v}
    if not evals:
        return
    classes = CLASS_NAMES[: len(next(iter(evals.values()))["map_per_class"])]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.0), sharey=False)
    x = np.arange(len(classes))
    w = 0.8 / max(len(evals), 1)
    for i, (tag, e) in enumerate(evals.items()):
        axes[0].bar(x + (i - (len(evals) - 1) / 2) * w, [v * 100 for v in e["map_per_class"]], w,
                    label=RUN_LABELS.get(tag, tag))
        axes[1].bar(x + (i - (len(evals) - 1) / 2) * w, e["f1_per_class"], w,
                    label=RUN_LABELS.get(tag, tag))
    axes[0].set_xticks(x, classes)
    axes[0].set_ylabel("AP50 (%)")
    axes[0].set_title("(a) Per-class AP50")
    axes[1].set_xticks(x, classes)
    axes[1].set_ylabel("F1")
    axes[1].set_title("(b) Per-class F1")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig09_per_class_ap.png")
    plt.close(fig)


def fig_pr_curves(tag="A4_yolov9s_fusion", split="test") -> None:
    """Per-class precision-recall curves computed from the cached predictions."""
    try:
        from src.analysis.error_analysis import load_gt, predict_tag
        from src.eval_coco import pr_curve
    except Exception:
        return
    if not (C.RUNS / tag / "weights" / "best.pt").exists():
        return
    gts, _ = load_gt(split)
    preds = predict_tag(tag, split)
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for i, name in enumerate(CLASS_NAMES):
        rec, prec = pr_curve(preds, gts, len(CLASS_NAMES), i)
        ap = float(np.trapezoid(prec, rec)) if hasattr(np, "trapezoid") else float(np.trapz(prec, rec))
        ax.plot(rec, prec, lw=1.8, color=CLASS_COLORS.get(name), label=f"{name} (AP={ap:.3f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Precision-Recall curves, {RUN_LABELS.get(tag, tag)} ({split})")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig10_pr_curves.png")
    plt.close(fig)


def fig_confusion(tag="A4_yolov9s_fusion", split="test") -> None:
    """Confusion matrix recomputed from predictions (paper Fig. 11)."""
    try:
        from src.analysis.error_analysis import compute_confusion, load_gt, predict_tag
    except Exception:
        return
    if not (C.RUNS / tag / "weights" / "best.pt").exists():
        return
    gts, _ = load_gt(split)
    preds = predict_tag(tag, split)
    cm = compute_confusion(preds, gts, len(CLASS_NAMES))
    labels = CLASS_NAMES[:cm.shape[0] - 1] + ["background"]
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1e-9)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("true")
    ax.set_ylabel("predicted")
    for i in range(cmn.shape[0]):
        for j in range(cmn.shape[1]):
            if cm[i, j] > 0:
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "#222")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_title(f"Confusion matrix (normalised), {RUN_LABELS.get(tag, tag)} ({split}), conf>=0.25")
    fig.tight_layout()
    fig.savefig(F_DIR / f"fig11_confusion_{tag}.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
# Fig. 4 / 7 / 8 : qualitative baseline vs proposed
# ---------------------------------------------------------------------------------------
def fig_qualitative(base_tag="A0_yolov9s_baseline", prop_tag="A4_yolov9s_fusion",
                    n_images: int = 3, conf: float = 0.25) -> None:
    from ultralytics import YOLO

    pb = C.RUNS / base_tag / "weights" / "best.pt"
    pp = C.RUNS / prop_tag / "weights" / "best.pt"
    if not (pb.exists() and pp.exists()):
        return
    mb, mp = YOLO(str(pb)), YOLO(str(pp))
    root = C.DATA_PROC / "rdd2022_china_motorbike_512"
    # pick test images with several GT boxes, preferring small objects
    cands = []
    for lbl in sorted((root / "labels" / "test").glob("*.txt")):
        n = len(lbl.read_text().splitlines())
        if 2 <= n <= 8:
            cands.append((n, lbl.stem))
    cands = sorted(cands, reverse=True)[:n_images]
    if not cands:
        return
    fig, axes = plt.subplots(len(cands), 2, figsize=(11, 3.6 * len(cands)))
    if len(cands) == 1:
        axes = np.array([axes])
    for row, (_n, stem) in enumerate(cands):
        img_path = root / "images" / "test" / f"{stem}.jpg"
        img = C.imread_u(img_path)
        rgb = img[:, :, ::-1]
        gt_lines = (root / "labels" / "test" / f"{stem}.txt").read_text().splitlines()
        for col, (model, title) in enumerate(((mb, "YOLOv9s (baseline)"),
                                              (mp, "YOLOv9s-Fusion (proposed)"))):
            ax = axes[row, col]
            ax.imshow(rgb)
            h, w = rgb.shape[:2]
            for line in gt_lines:  # ground truth in green
                t = line.split()
                if len(t) < 5:
                    continue
                x, y, bw, bh = map(float, t[1:5])
                ax.add_patch(plt.Rectangle(((x - bw / 2) * w, (y - bh / 2) * h), bw * w, bh * h,
                                           fill=False, ec="#00A650", lw=1.4, ls="--"))
            res = model.predict(img, imgsz=512, conf=conf, verbose=False)[0]
            for box, cls, cf in zip(res.boxes.xyxy.cpu().numpy(),
                                    res.boxes.cls.cpu().numpy(),
                                    res.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = box
                name = CLASS_NAMES[int(cls)] if int(cls) < len(CLASS_NAMES) else str(int(cls))
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                           ec=CLASS_COLORS.get(name, "#D1495B"), lw=1.8))
                ax.text(x1 + 1, y1 - 3, f"{name} {cf:.2f}", fontsize=6.5, color="w",
                        bbox=dict(fc=CLASS_COLORS.get(name, "#D1495B"), ec="none", pad=1.0))
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        axes[row, 0].set_ylabel(stem, fontsize=7)
    fig.suptitle("Qualitative comparison on the held-out test split "
                 "(dashed green = ground truth)", fontsize=11)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig12_qualitative.png", dpi=200)
    plt.close(fig)


def fig_pred_confidence(base_tag="A0_yolov9s_baseline", prop_tag="A4_yolov9s_fusion") -> None:
    """Distribution of true-positive confidences, baseline vs proposed (paper Fig. 4 claim)."""
    from ultralytics import YOLO

    pb = C.RUNS / base_tag / "weights" / "best.pt"
    pp = C.RUNS / prop_tag / "weights" / "best.pt"
    if not (pb.exists() and pp.exists()):
        return
    root = C.DATA_PROC / "rdd2022_china_motorbike_512"
    imgs = sorted((root / "images" / "test").glob("*.jpg"))[:80]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    for path, label in ((pb, "YOLOv9s"), (pp, "YOLOv9s-Fusion")):
        model = YOLO(str(path))
        confs = []
        for p in imgs:
            r = model.predict(C.imread_u(p), imgsz=512, conf=0.25, verbose=False)[0]
            confs.extend(r.boxes.conf.cpu().numpy().tolist())
        if confs:
            ax.hist(confs, bins=np.linspace(0.25, 1.0, 30), histtype="step", lw=1.8,
                    density=True, label=f"{label} (n={len(confs)}, mean={np.mean(confs):.2f})")
    ax.set_xlabel("confidence of kept detections (conf > 0.25)")
    ax.set_ylabel("density")
    ax.set_title("Detection confidence distribution")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig13_confidence.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["A0_yolov9s_baseline", "A4_yolov9s_fusion"])
    ap.add_argument("--skip-qualitative", action="store_true")
    args = ap.parse_args()

    fig_dataset()
    fig_class_distribution()
    fig_box_stats()
    fig_training_curves(tuple(args.tags))
    fig_lr_curve(tuple(args.tags))
    fig_ablation()
    fig_comparison()
    fig_per_class(tuple(args.tags))
    fig_pr_curves(args.tags[-1])
    fig_confusion(args.tags[-1])
    if not args.skip_qualitative:
        fig_qualitative(args.tags[0], args.tags[-1])
        fig_pred_confidence(args.tags[0], args.tags[-1])
    print("figures written to", F_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
