"""Partial weight transfer from a COCO-pretrained YOLOv9s into the Fusion variants.

The Fusion models contain new layers, so ultralytics' key-name based ``intersect_dicts``
would drop most of the backbone (layer indices shift after the inserted blocks).  This
module instead walks both ``nn.Sequential`` layer lists and copies a pretrained layer
whenever *type and every parameter shape* match, in order.  New layers keep their random
initialisation, which is exactly the standard "pretrain + fine-tune" setting and is
applied identically to every variant (baseline, +arch, full Fusion).

Returns a small report so the transferred ratio can be logged in the paper tables.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


def _layer_signature(module: nn.Module):
    sd = module.state_dict()
    return type(module).__name__, {k: tuple(v.shape) for k, v in sd.items()}


def transfer_weights(target: nn.Module, source_ckpt, verbose: bool = True) -> dict:
    """Copy matching layers from ``source_ckpt`` into ``target`` (both DetectionModel)."""
    if isinstance(source_ckpt, (str, Path)):
        ckpt = torch.load(source_ckpt, map_location="cpu", weights_only=False)
        source = ckpt.get("model", ckpt["ema"] if "ema" in ckpt else ckpt) if isinstance(ckpt, dict) else ckpt
    else:
        source = source_ckpt
    src_layers = list(source.model)
    tgt_layers = list(target.model)

    matched, copied_params = 0, 0
    used: dict[int, int] = {}   # source layer -> times reused
    for tl in tgt_layers:
        tname, tshapes = _layer_signature(tl)
        for si, sl in enumerate(src_layers):
            if used.get(si, 0) >= 2:      # a pretrained block may be reused twice
                continue
            sname, sshapes = _layer_signature(sl)
            if sname != tname or sshapes != tshapes:
                continue
            tl.load_state_dict(sl.state_dict(), strict=True)
            matched += 1
            copied_params += sum(p.numel() for p in tl.parameters())
            used[si] = used.get(si, 0) + 1
            break

    report = dict(matched_layers=matched, target_layers=len(tgt_layers),
                  source_layers=len(src_layers), copied_params=copied_params,
                  target_params=sum(p.numel() for p in target.parameters()))
    report["copied_ratio"] = round(report["copied_params"] / max(report["target_params"], 1), 4)
    if verbose:
        print(f"[pretrained] copied {matched}/{len(tgt_layers)} layers, "
              f"{copied_params/1e6:.2f}M / {report['target_params']/1e6:.2f}M params "
              f"({report['copied_ratio']*100:.1f}%)")
    return report
