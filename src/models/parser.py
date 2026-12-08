"""A ``parse_model`` that understands the YOLOv9s-Fusion layers.

ultralytics builds every detection model by calling ``parse_model`` from
``ultralytics.nn.tasks``.  That function looks layer classes up in the module globals and
only knows a fixed set of channel rules.  Instead of forking the whole trainer we inject
our classes into that namespace and wrap ``parse_model``: YAMLs without Fusion layers are
delegated to the original implementation (so the baseline model is byte-identical to
upstream YOLOv9s), while Fusion YAMLs go through :func:`parse_model_custom`.
"""
from __future__ import annotations

import ast
import contextlib
import re
from pathlib import Path

import torch
import torch.nn as nn
import yaml as _yaml

import ultralytics.nn.tasks as tasks
from ultralytics.nn.modules import (
    AConv,
    Concat,
    Conv,
    Detect,
    ELAN1,
    RepNCSPELAN4,
    SPPELAN,
)
from ultralytics.utils import LOGGER

from .fusion_modules import LevelRefine, MultiScaleContext, ResizeConcat, TransformerFusion, ZeroGate

FUSION_LAYERS = {
    "TransformerFusion": TransformerFusion,
    "MultiScaleContext": MultiScaleContext,
    "LevelRefine": LevelRefine,
    "ResizeConcat": ResizeConcat,
    "ZeroGate": ZeroGate,
}

_STD_SINGLE = {Conv, AConv, RepNCSPELAN4, SPPELAN, ELAN1}
_STD_REPEAT = {RepNCSPELAN4, SPPELAN, ELAN1}

_PATCHED = False


def load_yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        d = _yaml.safe_load(f)
    return d


def has_fusion_layers(d: dict) -> bool:
    for _f, _n, m, _a in d.get("backbone", []) + d.get("head", []):
        if isinstance(m, str) and m.split(".")[-1] in FUSION_LAYERS:
            return True
    return False


def _resolve(name: str):
    if name.startswith("nn."):
        return getattr(torch.nn, name[3:])
    if name in FUSION_LAYERS:
        return FUSION_LAYERS[name]
    return None


def parse_model_custom(d: dict, ch: int, verbose: bool = True):
    """Channel-aware parser for the Fusion YAMLs (fixed scale, no depth/width gain)."""
    nc = d.get("nc", 80)
    names = d.get("names")
    ch = [ch]
    layers, save, c2 = [], [], ch[-1]

    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
        cls = _resolve(m)
        if cls is None:
            # fall back to the ultralytics namespace for standard layers
            cls = getattr(torch.nn, m[3:]) if "nn." in m else getattr(tasks, m)
        args = list(args)
        for j, a in enumerate(args):  # resolve "nc", "None", numbers written as strings
            if isinstance(a, str):
                with contextlib.suppress(ValueError, NameError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)

        if cls in _STD_SINGLE:
            c1, c2 = ch[f], args[0]
            args = [c1, c2, *args[1:]]
            if cls in _STD_REPEAT and n > 1:
                args.insert(2, n)
                n = 1
        elif cls is TransformerFusion:
            c1 = ch[f]
            c2 = c1
            args = [c1, *args]
        elif cls is MultiScaleContext:
            c2 = args[0]
            args = [tuple(ch[j] for j in f), c2, *args[1:]]
        elif cls is LevelRefine:
            c1 = ch[f] if isinstance(f, int) else sum(ch[j] for j in f)
            c2 = args[0]
            args = [c1, c2, *args[1:]]
        elif cls is Concat:
            c2 = sum(ch[j] for j in f)
        elif cls is ResizeConcat:
            c2 = sum(ch[j] for j in f)
            args = [1]
        elif cls is ZeroGate:
            c2 = ch[f]
            args = [c2]
        elif cls in {Detect} or (isinstance(cls, type) and cls.__name__ in
                                 {"Detect", "Segment", "Pose", "OBB"}):
            args.append([ch[j] for j in f])
        else:  # nn.Upsample and friends keep the channel count
            c2 = ch[f]

        m_ = nn.Sequential(*(cls(*args) for _ in range(n))) if n > 1 else cls(*args)
        t = str(m_)[8:-2].replace("__main__.", "")
        m_.np = sum(x.numel() for x in m_.parameters())
        m_.i, m_.f, m_.type = i, f, t
        if verbose:
            LOGGER.info(f"{i:>3}{str(f):>20}{n:>3}{m_.np:10.0f}  {t:<45}{str(args):<30}")
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return nn.Sequential(*layers), sorted(save)


def patch() -> None:
    """Install the wrapper exactly once (idempotent)."""
    global _PATCHED
    if _PATCHED:
        return
    for k, v in FUSION_LAYERS.items():
        setattr(tasks, k, v)
    orig = tasks.parse_model

    def parse_model(d, ch, verbose=True):  # noqa: ANN001
        if has_fusion_layers(d):
            return parse_model_custom(d, ch, verbose)
        return orig(d, ch, verbose)

    tasks.parse_model = parse_model
    _PATCHED = True
