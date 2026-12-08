"""Shared paths, IO helpers and plotting style for the YOLOv9s-Fusion reproduction.

Everything in the project imports from here so that the directory layout and the
figure style stay consistent.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
CONFIGS = ROOT / "configs"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
METRICS = RESULTS / "metrics"
PREDICTIONS = RESULTS / "predictions"
REPORTS = ROOT / "report"
WORK = ROOT / "_work"

for _p in (DATA_PROC, CONFIGS, RUNS, FIGURES, TABLES, METRICS, PREDICTIONS, REPORTS, WORK):
    _p.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------------------
# class definitions (paper Table II / Table III)
# --------------------------------------------------------------------------------------
# The public RDD2022 China split released through CRDDC'2022 carries five labels: D00,
# D10, D20, D40 and "Repair".  Both the 4-class HF export and the 5-class GitHub mirror
# are supported; the class list is always read from the source, never guessed.
CLASS_ALIASES = {
    "d00": "D00", "d10": "D10", "d20": "D20", "d40": "D40",
    "repair": "Repair", "d01": "D01", "d11": "D11", "d43": "D43", "d44": "D44",
}
CLASS_LONG = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
    "Repair": "repair / patched area",
}

# paper Table III (5 classes, China, 1976 images, 4926 labels)
PAPER_TABLE3 = {
    "images": 1976,
    "classes": ["D00", "D10", "D20", "Repair", "D40"],
    "labels": {"D00": 2678, "D10": 1096, "D20": 641, "Repair": 276, "D40": 235},
    "splits": {  # train / val / test
        "D00": (2155, 265, 258),
        "D10": (861, 114, 121),
        "D20": (519, 63, 59),
        "Repair": (207, 31, 38),
        "D40": (178, 28, 29),
    },
    "split_images": (1580, 197, 199),
    "total_row_printed": (4926, 6781, 797, 850),  # as printed in the paper (inconsistent)
}

# paper Table V (contrast experiments)
PAPER_TABLE5 = {
    "YOLOv5s (baseline)": dict(mAP50=59.5, mAP50_95=25.4, F1=0.60, params=1.7, gflops=4.2),
    "YOLO-LRDD": dict(mAP50=64.2, mAP50_95=29.3, F1=0.63, params=2.3, gflops=6.1),
    "YOLOv8n": dict(mAP50=69.2, mAP50_95=38.0, F1=0.67, params=3.1, gflops=8.2),
    "YOLOv8-PD": dict(mAP50=70.6, mAP50_95=39.5, F1=0.68, params=2.3, gflops=6.1),
    "Faster-RCNN": dict(mAP50=51.2, mAP50_95=22.5, F1=0.494, params=137.1, gflops=370.2),
    "YOLOv9s-Fusion (ours)": dict(mAP50=80.8, mAP50_95=54.8, F1=0.85, params=7.2, gflops=26.7),
}

# paper Table IV
PAPER_TABLE4 = {
    "baseline": "YOLOv9s: SGD, static LR, standard aug, mAP 0.67",
    "enhanced": "YOLOv9s-Fusion: AGC+Lookahead, cosine, advanced aug, mAP 0.81",
}


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch is optional for pure-data scripts
        pass


def read_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_np_default)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        return out[0] if out else "CPU"
    except Exception:
        return "CPU"


def setup_matplotlib(style: str = "paper") -> None:
    """Consistent, print-ready matplotlib style (Times-like serif, no top/right spines)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.6,
        "axes.prop_cycle": matplotlib.cycler(
            color=["#2E5EAA", "#D1495B", "#00798C", "#EDAE49", "#6A4C93", "#8A8D91"]
        ),
    })
    return plt


def log(msg: str) -> None:
    print(f"[{os.path.basename(sys.argv[0])}] {msg}", flush=True)


# --------------------------------------------------------------------------------------
# Unicode-safe image IO
# --------------------------------------------------------------------------------------
# cv2.imread/imwrite go through the ANSI file API on Windows and silently fail for paths
# containing non-ASCII characters (this workspace path contains Chinese).  Reading/writing
# via numpy buffers + imdecode/imencode is the documented workaround.
def imread_u(path):
    import cv2

    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def imwrite_u(path, img, quality: int = 95) -> bool:
    import cv2

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if ext in (".jpg", ".jpeg") else [])
    if not ok:
        return False
    try:
        buf.tofile(str(path))
        return True
    except Exception:
        return False
