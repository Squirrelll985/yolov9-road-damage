#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sequential experiment queue (resumable).

Usage
    python run_all.py --stage ablation      # paper ablation + proposed model
    python run_all.py --stage contrast      # Table V baselines
    python run_all.py --stage all

Every job is a ``src/train.py`` call; finished jobs are detected by the presence of
``runs/<tag>/weights/best.pt`` plus a ``.done`` marker, so the queue can be interrupted
and restarted at any time.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
RUNS = ROOT / "runs"
LOGS = RUNS / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------------------
# experiment matrix
# ---------------------------------------------------------------------------------------
# tag, variant, recipe, epochs, batch, extra args
# tag, variant, recipe, epochs, batch, extra args
# Two lanes run concurrently (one model per 60 W laptop GPU keeps both lanes fed).
# One GPU => one process: the lanes are just priority-ordered halves of the same queue.
LANE_A = [
    ("A4_yolov9s_fusion",            "yolov9s_fusion", "advanced",  90, 12, {}),
    ("A0_yolov9s_baseline",          "yolov9s",        "standard",  70, 16, {}),
    ("A1_yolov9s_arch",              "yolov9s_arch",   "standard",  40, 12, {}),
    ("A2_arch_dynamic_opt",          "yolov9s_arch",   "dynamic",   40, 12, {}),
    ("A3_arch_dynamic_advanced_aug", "yolov9s_arch",   "advanced",  40, 12, {}),
]
LANE_B = [
    ("C1_yolov8n",                   "yolov8n",        "advanced",  25, 16, {}),
    ("C2_yolov5su",                  "yolov5su",       "advanced",  25, 16, {}),
    ("C3_yolo_lrdd",                 "yolo_lrdd",      "advanced",  25, 16, {}),
    ("C4_yolov8_pd",                 "yolov8_pd",      "advanced",  25, 20, {}),
    # extra control: the full architecture with the *proven* SGD recipe, so the
    # architecture effect can be separated from the (noisy) dynamic-optimizer recipe
    ("A5_fusion_standard_recipe",    "yolov9s_fusion", "standard",  60, 12, {}),
]
ABLATION = LANE_A + LANE_B


def job_done(tag: str) -> bool:
    return (RUNS / tag / ".done").exists()


def run_job(tag, variant, recipe, epochs, batch, extra) -> int:
    if job_done(tag):
        print(f"[queue] skip {tag} (done)", flush=True)
        return 0
    log = LOGS / f"{tag}.log"
    cmd = [PY, "-X", "utf8", str(ROOT / "src" / "train.py"),
           "--variant", variant, "--recipe", recipe, "--epochs", str(epochs),
           "--batch", str(batch), "--tag", tag, "--workers", "4",
           "--extra", json.dumps(extra)]
    print(f"[queue] START {tag}: {' '.join(cmd[3:])}", flush=True)
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)} =====\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 3600
    ok = (RUNS / tag / "weights" / "best.pt").exists()
    print(f"[queue] END   {tag}: rc={p.returncode} ok={ok} {dt:.2f}h", flush=True)
    if p.returncode == 0 and ok:
        (RUNS / tag / ".done").write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {dt:.2f}h\n")
    return p.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="ablation",
                    choices=["ablation", "contrast", "all", "laneA", "laneB"])
    ap.add_argument("--only", default="", help="comma separated tags to run")
    args = ap.parse_args()

    jobs = []
    if args.stage == "laneA":
        jobs = list(LANE_A)
    elif args.stage == "laneB":
        jobs = list(LANE_B)
    elif args.stage == "all":
        jobs = list(LANE_A) + list(LANE_B)
    elif args.stage == "ablation":
        jobs = list(LANE_A)
    if args.only:
        keep = {t.strip() for t in args.only.split(",")}
        jobs = [j for j in jobs if j[0] in keep]

    print(f"[queue] {len(jobs)} jobs", flush=True)
    for j in jobs:
        run_job(*j)
    print("[queue] all jobs finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
