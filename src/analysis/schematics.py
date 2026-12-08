#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Schematic figures: overall workflow (paper Fig. 1) and YOLOv9s-Fusion architecture
(paper Fig. 3).  Drawn with matplotlib so they are vector-crisp and version-controlled.

Usage: python src/analysis/schematics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import common as C  # noqa: E402

plt = C.setup_matplotlib()
F_DIR = C.FIGURES

BLUE = "#2E5EAA"
RED = "#D1495B"
GREEN = "#00798C"
ORANGE = "#EDAE49"
PURPLE = "#6A4C93"
GREY = "#8A8D91"


def box(ax, x, y, w, h, text, fc="#ffffff", ec=BLUE, fs=8, lw=1.3, style="round,pad=0.02",
        tc="#111111", bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, weight="bold" if bold else "normal", wrap=True)
    return (x, y, w, h)


def arrow(ax, p1, p2, color=GREY, lw=1.3, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=10,
                                 color=color, lw=lw, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def fig_workflow() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 6.4))
    ax.set_xlim(0, 132); ax.set_ylim(0, 64); ax.axis("off")

    # stage 1: data
    box(ax, 2, 44, 24, 14, "RDD2022 (CRDDC'2022)\nChina_MotorBike\n1976 images / 4926 boxes\n5 classes",
        fc="#EEF3FB", ec=BLUE, fs=8, bold=True)
    box(ax, 30, 44, 24, 14, "Preprocessing\n\n512x512 letterbox\nclass-wise stratified\n80 / 10 / 10 split",
        fc="#EEF3FB", ec=BLUE, fs=8)
    box(ax, 58, 47, 20, 8, "train 1580\nval 197", fc="#ffffff", ec=BLUE, fs=8)
    box(ax, 58, 37, 20, 8, "test 199\n(held out)", fc="#ffffff", ec=BLUE, fs=8)
    arrow(ax, (26, 51), (30, 51))
    arrow(ax, (54, 51), (58, 51))
    arrow(ax, (54, 48), (58, 41))

    # stage 2: model
    box(ax, 84, 40, 22, 18,
        "YOLOv9s-Fusion\n\nGELAN backbone\n+ RepNCSPELAN / AConv\n+ TransformerFusion\n"
        "+ multi-scale $\\lambda$-fusion\n+ LevelRefine heads", fc="#FDEEF0", ec=RED, fs=7.8, bold=False)
    arrow(ax, (78, 51), (84, 51))
    box(ax, 84, 24, 22, 13,
        "Training recipe\n\ncosine + adaptive decay\nAGC + Lookahead\nmosaic / mixup / rotate\nselective masking",
        fc="#F3F0F8", ec=PURPLE, fs=7.8)
    arrow(ax, (95, 40), (95, 37))

    # stage 3: evaluation
    box(ax, 110, 44, 20, 14, "Evaluation\n\nmAP50 / mAP50-95\nP / R / F1\nparams / GFLOPs / latency",
        fc="#EAF4F2", ec=GREEN, fs=8)
    arrow(ax, (106, 51), (110, 51))
    box(ax, 110, 24, 20, 13, "Two experiment blocks\n\nablation A0-A4\ncontrast C1-C4 + Faster-RCNN",
        fc="#EAF4F2", ec=GREEN, fs=7.8)
    arrow(ax, (106, 30), (110, 30))

    # bottom: paper targets
    box(ax, 2, 4, 60, 14,
        "Reproduction targets (paper):  mAP50 = 80.8 %,  mAP50-95 = 54.8 %,  F1 = 0.85,\n"
        "Params = 7.2 M,  GFLOPs = 26.7 (@640),  100 ms/frame on Jetson Nano",
        fc="#FFF7E8", ec=ORANGE, fs=8)
    box(ax, 66, 4, 40, 14,
        "Verified dataset match: per-class label counts and the 1580/197/199 split\n"
        "reproduce paper Table III exactly (D10/D40 off by 1-2 boxes).",
        fc="#EAF4F2", ec=GREEN, fs=8)
    box(ax, 110, 4, 20, 14, "Report:\nagreement &\ngap analysis", fc="#F1F1F1", ec=GREY, fs=8)

    ax.text(2, 61, "Data", fontsize=10, color=BLUE, weight="bold")
    ax.text(30, 61, "Protocol", fontsize=10, color=BLUE, weight="bold")
    ax.text(84, 61, "Model & recipe", fontsize=10, color=RED, weight="bold")
    ax.text(110, 61, "Assessment", fontsize=10, color=GREEN, weight="bold")
    ax.set_title("Reproduction workflow of Khan et al., 'Real-Time Road Damage Detection Using an "
                 "Optimized YOLOv9s-Fusion in IoT Infrastructure' (IEEE IoT-J 2025)", fontsize=10)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig01_workflow.png", dpi=300)
    plt.close(fig)


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.6, 8.4))
    ax.set_xlim(0, 136); ax.set_ylim(0, 84); ax.axis("off")

    # ---- column layout -------------------------------------------------------------
    col = [4, 30, 52, 74, 100, 120]
    y0 = 46
    bh, bw = 8.6, 20

    # backbone (left, vertical)
    back = [
        ("Conv k3s2  32ch  /2", 76),
        ("Conv k3s2  64ch  /4", 68),
        ("ELAN1  64ch /4", 60),
        ("AConv  128ch /8  (P3)", 52),
        ("RepNCSPELAN4 128ch /8", 44),
        ("AConv  192ch /16 (P4)", 36),
        ("RepNCSPELAN4 192ch /16", 28),
        ("AConv  256ch /32 (P5)", 20),
        ("RepNCSPELAN4 256ch /32", 12),
        ("SPPELAN 256ch /32", 4),
    ]
    for i, (t, y) in enumerate(back):
        fc = "#EEF3FB" if i < 4 else "#E6EEF9"
        box(ax, col[0], y, 24, bh - 1.2, t, fc=fc, ec=BLUE, fs=7)
        if i:
            arrow(ax, (col[0] + 12, back[i - 1][1]), (col[0] + 12, y + bh - 1.2))

    # enhanced backbone additions
    box(ax, col[1], 52, 18, 7.2, "RepNCSPELAN4 256  (extra)", fc="#FDEEF0", ec=RED, fs=7)
    box(ax, col[1], 42, 18, 7.2, "TransformerFusion\n(4 heads, depth 2)", fc="#FDEEF0", ec=RED, fs=7)
    box(ax, col[1], 31, 18, 7.2, "AConv 256 /64\n(auxiliary branch)", fc="#FDEEF0", ec=RED, fs=7)
    box(ax, col[1], 21, 18, 7.2, "RepNCSPELAN4 256 /64", fc="#FDEEF0", ec=RED, fs=7)
    box(ax, col[1], 11, 18, 7.2, "SPPELAN 256 /64", fc="#FDEEF0", ec=RED, fs=7)
    arrow(ax, (col[0] + 24, 8.8), (col[1], 55.6), color=BLUE)
    for a, b in ((55.6, 45.6), (45.6, 34.6), (34.6, 24.6), (24.6, 14.6)):
        arrow(ax, (col[1] + 9, a), (col[1] + 9, b), color=RED)

    # neck (top-down / bottom-up)
    neck = [
        ("Upsample + Concat  448", 62, col[2]),
        ("RepNCSPELAN4 192  (P4')", 54, col[2]),
        ("Upsample + Concat  320", 46, col[2]),
        ("RepNCSPELAN4 128  (P3')", 38, col[2]),
        ("AConv 96 + Concat 288", 30, col[2]),
        ("RepNCSPELAN4 192 (P4'')", 22, col[2]),
        ("AConv 128 + Concat 384", 14, col[2]),
        ("RepNCSPELAN4 256 (P5'')", 6, col[2]),
    ]
    for t, y, x in neck:
        box(ax, x, y, 18, 7.0, t, fc="#EAF4F2", ec=GREEN, fs=6.8)
    arrow(ax, (col[1] + 18, 46), (col[2], 65.5), color=GREEN)
    for i in range(len(neck) - 1):
        arrow(ax, (col[2] + 9, neck[i][1]), (col[2] + 9, neck[i + 1][1] + 7.0), color=GREEN)

    # fusion modules
    box(ax, col[3], 34, 18, 12,
        "MultiScaleContext\nEq. (4)\n$F=\\sum_i \\lambda_i F_i$\nsoftmax($\\lambda$)",
        fc="#F3F0F8", ec=PURPLE, fs=7.4, bold=True)
    box(ax, col[3], 20, 18, 8, "Transformer context\n(1 block)", fc="#F3F0F8", ec=PURPLE, fs=7)
    for y in (45.5, 25.5, 9.5):
        arrow(ax, (col[2] + 18, y), (col[3], 40), color=PURPLE, ls="--")

    # refinement heads
    for y, t in ((48, "LevelRefine 128  ->  P3"), (32, "LevelRefine 192  ->  P4"),
                 (16, "LevelRefine 256  ->  P5")):
        box(ax, col[4], y, 20, 8, t, fc="#FFF7E8", ec=ORANGE, fs=7)
    arrow(ax, (col[3] + 18, 40), (col[4], 52), color=PURPLE)
    arrow(ax, (col[3] + 18, 40), (col[4], 36), color=PURPLE)
    arrow(ax, (col[3] + 18, 40), (col[4], 20), color=PURPLE)
    for y, src in ((52, 38), (36, 22), (20, 6)):
        arrow(ax, (col[2] + 18, src), (col[4], y), color=GREY, ls=":")

    box(ax, col[5], 30, 13, 14, "Detect head\n(P3, P4, P5)\n5 classes", fc="#FDEEF0", ec=RED, fs=7.5,
        bold=True)
    for y in (52, 36, 20):
        arrow(ax, (col[4] + 20, y), (col[5], 37), color=ORANGE)

    # legend
    handles = [mpatches.Patch(fc="#E6EEF9", ec=BLUE, label="stock YOLOv9s blocks (COCO warm start)"),
               mpatches.Patch(fc="#FDEEF0", ec=RED, label="new / enhanced blocks"),
               mpatches.Patch(fc="#EAF4F2", ec=GREEN, label="FPN-PAN neck (stock shapes)"),
               mpatches.Patch(fc="#F3F0F8", ec=PURPLE, label="multi-scale fusion (Eq. 4)"),
               mpatches.Patch(fc="#FFF7E8", ec=ORANGE, label="adaptive refinement (Eq. 5)")]
    ax.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7.5,
              bbox_to_anchor=(0.5, -0.01))
    ax.set_title("YOLOv9s-Fusion: reproduced architecture (paper Fig. 3), channels at 512x512 input",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig14_architecture.png", dpi=300)
    plt.close(fig)


def fig_selective_mask() -> None:
    """Illustrate Eq. (3): the selective mask never covers annotated damage."""
    import numpy as np

    from src.models.fusion_modules import SelectiveMask

    root = C.DATA_PROC / "rdd2022_china_motorbike_512"
    img_path = sorted((root / "images" / "test").glob("*.jpg"))[0]
    img = C.imread_u(img_path)
    h, w = img.shape[:2]
    boxes = []
    for line in (root / "labels" / "test" / (img_path.stem + ".txt")).read_text().splitlines():
        t = line.split()
        if len(t) < 5:
            continue
        _, x, y, bw, bh = t[0], *map(float, t[1:5])
        boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)

    class _Inst:
        bboxes = boxes

    m = SelectiveMask(p=1.0, n_masks=3, seed=1)
    out = m({"img": img.copy(), "instances": _Inst()})["img"]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, im, title in ((axes[0], img, "original"), (axes[1], out, "selective masking, Eq. (3)")):
        ax.imshow(im[:, :, ::-1])
        for b in boxes:
            ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                                       ec="#00A650", lw=1.4, ls="--"))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("Selective masking (paper Eq. 3): background is erased, ground-truth damage "
                 "is preserved", fontsize=10)
    fig.tight_layout()
    fig.savefig(F_DIR / "fig15_selective_mask.png", dpi=250)
    plt.close(fig)


def main() -> int:
    fig_workflow()
    fig_architecture()
    try:
        fig_selective_mask()
    except Exception as exc:  # pragma: no cover
        print("selective-mask figure skipped:", exc)
    print("schematics written to", F_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
