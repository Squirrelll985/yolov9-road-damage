#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Model complexity + latency benchmark (paper Table V: Params / GFLOPs / inference time).

FLOPs are counted with ``torch.utils.flop_counter.FlopCounterMode`` instead of thop: thop
silently skips custom modules (the Fusion layers), while FlopCounterMode wraps every
aten op, so the numbers stay comparable across the baseline and the Fusion variants.

Latency is measured on the actual GPU of this machine (fp16 and fp32, batch 1 and 16) and
on the CPU (fp32, batch 1), with warm-up.  The paper reports 100 ms/frame on a Jetson Nano
(1.4 GB GPU memory); a 60 W RTX 4060 Laptop cannot be directly compared, so the report
quotes GPU latency as a relative indicator and gives an edge-style estimate via batch-1
FP32 CPU timing.

Usage:
    python src/benchmark.py [--tags A0_yolov9s_baseline A4_yolov9s_fusion] [--imgsz 512]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import common as C          # noqa: E402
from src.models import parser as P   # noqa: E402

P.patch()

from ultralytics import YOLO         # noqa: E402
from src.models.build import VARIANTS, build_model  # noqa: E402


def count_flops(model: torch.nn.Module, imgsz: int = 512) -> float:
    """Forward FLOPs (G) at a given input size using aten-level counting."""
    from torch.utils.flop_counter import FlopCounterMode

    model = model.eval()
    x = torch.zeros(1, 3, imgsz, imgsz)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return float(fc.get_total_flops()) / 1e9


def latency(model, imgsz=512, device="cuda", dtype=torch.float16, batch=1, warmup=10, iters=50):
    model = model.to(device=device, dtype=dtype).eval()
    x = torch.zeros(batch, 3, imgsz, imgsz, device=device, dtype=dtype)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
    return dict(ms_per_batch=dt * 1000, ms_per_image=dt * 1000 / batch,
                fps=batch / dt)


def gpu_memory(model, imgsz=512, batch=1):
    if not torch.cuda.is_available():
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    m = model.cuda().half().eval()
    x = torch.zeros(batch, 3, imgsz, imgsz, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        m(x)
    return torch.cuda.max_memory_allocated() / 1e9


def thop_gflops(model, imgsz: int) -> float:
    """ultralytics/thop GFLOPs - the convention the source paper quotes (26.7 @640)."""
    try:
        from ultralytics.utils.torch_utils import get_flops

        return round(float(get_flops(model, imgsz=imgsz)), 2)
    except Exception:
        return float("nan")


def benchmark_model(model, imgsz=512) -> dict:
    n_p = sum(p.numel() for p in model.parameters())
    out = dict(params=n_p, params_m=round(n_p / 1e6, 3),
               gflops_512=round(count_flops(model, 512), 2),
               gflops_640=round(count_flops(model, 640), 2),
               gflops_thop512=thop_gflops(model, 512),
               gflops_thop640=thop_gflops(model, 640))
    try:
        out["gpu_fp16_b1"] = latency(model, imgsz, "cuda", torch.float16, 1)
        out["gpu_fp16_b16"] = latency(model, imgsz, "cuda", torch.float16, 8)
        out["gpu_fp32_b1"] = latency(model, imgsz, "cuda", torch.float32, 1)
        out["gpu_mem_gb"] = round(gpu_memory(model, imgsz, 1), 3)
    except Exception as exc:  # pragma: no cover
        out["gpu_error"] = str(exc)
    try:
        out["cpu_fp32_b1"] = latency(model.float().cpu(), imgsz, "cpu", torch.float32, 1, warmup=3, iters=10)
    except Exception as exc:  # pragma: no cover
        out["cpu_error"] = str(exc)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=None)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--out", default=str(C.METRICS / "benchmark.json"))
    args = ap.parse_args()

    bench = {}
    # 1) trained checkpoints
    tags = args.tags or sorted(p.parent.parent.name for p in C.RUNS.glob("*/weights/best.pt"))
    for tag in tags:
        best = C.RUNS / tag / "weights" / "best.pt"
        if not best.exists():
            continue
        m = YOLO(str(best)).model
        C.log(f"benchmark {tag}")
        bench[tag] = benchmark_model(m, args.imgsz)
        bench[tag]["source"] = str(best)
        print(json_safe(bench[tag]))
    # 2) untrained architecture references (so params/GFLOPs exist even before training)
    for v in VARIANTS:
        if v in bench:
            continue
        try:
            m = build_model(v, nc=5, verbose=False)
            C.log(f"benchmark variant {v} (random init)")
            bench[f"arch::{v}"] = benchmark_model(m, args.imgsz)
        except Exception as exc:
            C.log(f"benchmark {v} failed: {exc}")
    C.write_json(args.out, bench)
    return 0


def json_safe(d):
    import json

    return json.dumps(d, default=str)[:400]


if __name__ == "__main__":
    sys.exit(main())
