#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fetch the COCO-pretrained checkpoints used for warm-starting every experiment.

`github.com/.../releases/download/...` is unreliable from this network (urllib gets
``RemoteDisconnected``), while ``gh-proxy.com`` mirrors it reliably, so the script uses
curl.exe through the mirror and verifies that each file is a real torch checkpoint.

Usage:
    python tools/fetch_weights.py [--names yolov9s.pt yolov5s.pt yolov8n.pt]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
BASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
MIRRORS = ["https://gh-proxy.com/" + BASE, BASE, "https://ghfast.top/" + BASE]


def fetch(name: str) -> bool:
    out = WEIGHTS / name
    if out.exists() and out.stat().st_size > 1_000_000:
        print(f"  {name}: already present ({out.stat().st_size/1e6:.1f} MB)")
        return True
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for base in MIRRORS:
        cmd = ["curl.exe", "-sL", "--max-time", "300", "-o", str(out),
               "-w", "%{http_code} %{size_download}", base + name]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=330)
            code, size = (r.stdout.split() + ["0", "0"])[:2]
            if code == "200" and out.exists() and out.stat().st_size > 1_000_000:
                import torch

                torch.load(out, map_location="cpu", weights_only=False)  # sanity check
                print(f"  {name}: ok via {base.split('/')[2]} ({out.stat().st_size/1e6:.1f} MB)")
                return True
        except Exception as exc:  # noqa: BLE001
            print(f"  {name}: {base.split('/')[2]} failed ({exc})")
    print(f"  {name}: FAILED")
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=["yolov9s.pt", "yolov5s.pt", "yolov8n.pt"])
    args = ap.parse_args()
    print(f"fetching COCO weights into {WEIGHTS}")
    ok = all([fetch(n) for n in args.names])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
