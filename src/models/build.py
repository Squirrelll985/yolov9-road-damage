"""Model factory: stock YOLOv9s baseline and the YOLOv9s-Fusion variants."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.nn.tasks import DetectionModel

from . import parser as P
from .fusion_modules import LevelRefine, MultiScaleContext, TransformerFusion

CFG_DIR = Path(__file__).resolve().parents[2] / "configs" / "models"

try:  # stock ultralytics configs (baseline / contrast models)
    import ultralytics

    _UP = Path(ultralytics.__file__).parent / "cfg" / "models"
except Exception:  # pragma: no cover
    _UP = CFG_DIR

VARIANTS = {
    "yolov9s": CFG_DIR / "yolov9s_base.yaml",          # stock backbone/head, nc patched at build
    "yolov9s_arch": CFG_DIR / "yolov9s_arch.yaml",     # + RepNCSPELAN/AConv backbone enhancement
    "yolov9s_fusion": CFG_DIR / "yolov9s_fusion.yaml",  # + TransformerFusion + multi-scale lambda fusion
    # contrast models from paper Table V (stock ultralytics configs)
    "yolov8n": _UP / "v8" / "yolov8n.yaml",
    "yolov5su": _UP / "v5" / "yolov5su.yaml",
    "yolo_lrdd": CFG_DIR / "yolo_lrdd.yaml",
    "yolov8_pd": CFG_DIR / "yolov8_pd.yaml",
}

PRETRAINED_FOR = {
    "yolov9s": "yolov9s.pt",
    "yolov9s_arch": "yolov9s.pt",
    "yolov9s_fusion": "yolov9s.pt",
    "yolov8n": "yolov8n.pt",
    "yolov8_pd": "yolov8n.pt",
    "yolov5su": "yolov5su.pt",
    "yolo_lrdd": "yolov5su.pt",
}


def build_model(variant: str = "yolov9s_fusion", nc: int = 5, ch: int = 3,
                verbose: bool = False, cfg: str | Path | None = None) -> DetectionModel:
    """Build a DetectionModel for one variant.

    ``yolov9s`` uses the *stock* ultralytics YAML so the baseline is exactly the published
    architecture; the Fusion variants are parsed by :mod:`src.models.parser`.
    """
    P.patch()
    if cfg is None:
        if variant not in VARIANTS:
            raise KeyError(f"unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
        cfg = VARIANTS[variant]
    model = DetectionModel(str(cfg), nc=nc, ch=ch, verbose=verbose)
    return model


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def gflops(model: nn.Module, imgsz: int = 512) -> float:
    """Forward-pass GFLOPs at a given input size (matches ultralytics' thop convention)."""
    try:
        from ultralytics.utils.torch_utils import get_flops

        return float(get_flops(model, imgsz=imgsz))
    except Exception:  # pragma: no cover
        return float("nan")


def summary(model: nn.Module, imgsz: int = 512) -> dict:
    n_p = count_params(model)
    n_l = len(list(model.modules()))
    return dict(params=n_p, params_m=round(n_p / 1e6, 3), layers=n_l,
                gflops=round(gflops(model, imgsz), 2), imgsz=imgsz)
