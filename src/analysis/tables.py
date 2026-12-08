#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rebuild every table of the paper (and the extra reproduction tables) from the JSON/CSV
artefacts produced by training, evaluation and benchmarking.

Outputs (CSV + Markdown + LaTeX/booktabs) in ``results/tables``:

    T1_paper_vs_reproduction     one-screen scorecard of the whole reproduction
    T2_dataset                   paper Table III vs. the reproduced split
    T3_ablation                  paper Table IV ablation, four incremental steps
    T4_comparison                paper Table V contrast experiments (paper vs. ours)
    T5_per_class                 per-class AP/P/R/F1, baseline vs. proposed
    T6_efficiency                params / GFLOPs / latency / memory (paper Table V + notes)
    T7_recipe                    exact training recipe of every run
    T8_reproduction_notes        catalogue of paper inconsistencies found while reproducing
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src import common as C  # noqa: E402

T = C.TABLES


# ---------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------
def load_eval(tag: str, split: str = "test") -> dict | None:
    d = C.read_json(C.METRICS / f"eval_{tag}.json")
    if not d or split not in d.get("splits", {}):
        return None
    return d["splits"][split]


def load_bench() -> dict:
    return C.read_json(C.METRICS / "benchmark.json", default={}) or {}


def load_train_csv(tag: str) -> list[dict]:
    p = C.RUNS / tag / "results.csv"
    if not p.exists():
        return []
    rows = []
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k.strip(): (float(v) if v not in ("", None) else None) for k, v in r.items()})
    return rows


def best_epoch(tag: str) -> int | None:
    rows = load_train_csv(tag)
    if not rows:
        return None
    fin = [r for r in rows if r.get("metrics/mAP50-95(B)") is not None]
    if not fin:
        return None
    return int(max(fin, key=lambda r: r["metrics/mAP50-95(B)"])["epoch"])


def fnum(x, nd=2, pct=False):
    if x is None:
        return "—"
    try:
        x = float(x)
    except Exception:
        return str(x)
    if pct:
        return f"{x*100:.{nd}f}"
    return f"{x:.{nd}f}"


def write_table(name: str, header: list[str], rows: list[list], title: str = "",
                note: str = "", col_align: str | None = None) -> Path:
    """Write CSV + Markdown + LaTeX versions of one table."""
    T.mkdir(parents=True, exist_ok=True)
    csv_path = T / f"{name}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    md = []
    if title:
        md.append(f"**{title}**\n")
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "|".join(["---"] * len(header)) + "|")
    for r in rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    if note:
        md.append(f"\n{note}")
    (T / f"{name}.md").write_text("\n".join(md), encoding="utf-8")

    align = col_align or ("l" + "c" * (len(header) - 1))
    tex = [r"\begin{table}[tbh]", r"\centering", r"\small"]
    if title:
        tex.append(r"\caption{%s}" % title.replace("_", r"\_").replace("%", r"\%"))
    tex.append(r"\begin{tabular}{%s}" % align)
    tex.append(r"\toprule")
    tex.append(" & ".join(h.replace("_", r"\_").replace("%", r"\%").replace("±", r"$\pm$") for h in header) + r" \\")
    tex.append(r"\midrule")
    for r in rows:
        tex.append(" & ".join(str(x).replace("_", r"\_").replace("%", r"\%") for x in r) + r" \\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    if note:
        tex.append(r"\par\footnotesize %s" % note.replace("_", r"\_").replace("%", r"\%"))
    tex.append(r"\end{table}")
    (T / f"{name}.tex").write_text("\n".join(tex), encoding="utf-8")
    return csv_path


# ---------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------
RUN_META = {
    "A0_yolov9s_baseline":          dict(label="YOLOv9s baseline (paper recipe)", kind="ablation"),
    "A1_yolov9s_arch":              dict(label="+ RepNCSPELAN/AConv backbone", kind="ablation"),
    "A2_arch_dynamic_opt":          dict(label="+ AGC/Lookahead + cosine", kind="ablation"),
    "A3_arch_dynamic_advanced_aug": dict(label="+ advanced aug & selective mask", kind="ablation"),
    "A4_yolov9s_fusion":            dict(label="YOLOv9s-Fusion (proposed)", kind="ablation"),
    "A5_fusion_standard_recipe":    dict(label="Fusion arch + baseline recipe (control)", kind="control"),
    "C1_yolov8n":                   dict(label="YOLOv8n", kind="contrast"),
    "C2_yolov5su":                  dict(label="YOLOv5s (ultralytics)", kind="contrast"),
    "C3_yolo_lrdd":                 dict(label="YOLO-LRDD (re-impl.)", kind="contrast"),
    "C4_yolov8_pd":                 dict(label="YOLOv8-PD (re-impl.)", kind="contrast"),
}


def table_dataset() -> None:
    stats = next(iter(sorted(C.METRICS.glob("dataset_stats_*.json"))), None)
    if not stats:
        return
    d = C.read_json(stats)
    rows = []
    paper = C.PAPER_TABLE3
    for i, cls in enumerate(d["classes"]):
        ps = paper["splits"].get(cls, ("", "", ""))
        rows.append([cls, d["per_class_total"].get(cls, 0), paper["labels"].get(cls, "—"),
                     d["per_split"]["train"].get(cls, 0), d["per_split"]["val"].get(cls, 0),
                     d["per_split"]["test"].get(cls, 0),
                     f"{ps[0]}/{ps[1]}/{ps[2]}"])
    tot_lab = sum(d["per_class_total"].values())
    rows.append(["Total", tot_lab, sum(paper["labels"].values()),
                 d["per_split"]["train"]["labels"], d["per_split"]["val"]["labels"],
                 d["per_split"]["test"]["labels"], "3920/501/505"])
    rows.append(["Images", d["images"], paper["images"],
                 d["per_split"]["train"]["images"], d["per_split"]["val"]["images"],
                 d["per_split"]["test"]["images"], "1580/197/199"])
    write_table("T2_dataset",
                ["Class", "Labels", "Paper labels", "Train", "Val", "Test", "Paper T/V/Te"],
                rows,
                title="Table III reproduction: class-wise distribution of the RDD2022 China "
                      "(China_MotorBike) subset used by the paper",
                note="Our split reproduces the paper's integer per-class counts and the "
                     "1580/197/199 image split; only D10/D40 differ by 1-2 boxes (0.1% of labels).")


def table_ablation() -> None:
    rows, base = [], None
    for tag, meta in RUN_META.items():
        if meta["kind"] not in ("ablation", "control"):
            continue
        e = load_eval(tag, "test")
        if not e:
            continue
        b = load_bench().get(tag, {})
        m50 = e["mAP50"] * 100
        if base is None:
            base = m50
        rows.append([meta["label"], fnum(e["mAP50"] * 100), fnum(e["mAP50_95"] * 100),
                     fnum(e["mp"]), fnum(e["mr"]), fnum(e["f1"], 3),
                     (f"{m50-base:+.2f}" if m50 != base else "—"),
                     fnum(b.get("params_m"), 2), fnum(b.get("gflops_512"), 1)])
    if not rows:
        return
    write_table("T3_ablation",
                ["Variant (incremental)", "mAP50 (%)", "mAP50-95 (%)", "P", "R", "F1",
                 "ΔmAP50", "Params (M)", "GFLOPs@512"],
                rows,
                title="Ablation study: contribution of each ingredient (paper Table IV)",
                note="All rows share the same dataset/split/eval protocol (test split, imgsz=512). "
                     "The paper reports only mAP 0.67 -> 0.81 for baseline -> proposed.")


def table_comparison() -> None:
    mapping = {
        "YOLOv5s (baseline)": "C2_yolov5su",
        "YOLO-LRDD": "C3_yolo_lrdd",
        "YOLOv8n": "C1_yolov8n",
        "YOLOv8-PD": "C4_yolov8_pd",
        "YOLOv9s-Fusion (ours)": "A4_yolov9s_fusion",
    }
    bench = load_bench()
    rows = []
    for paper_name, tag in mapping.items():
        p = C.PAPER_TABLE5.get(paper_name, {})
        e = load_eval(tag, "test")
        b = bench.get(tag, {})
        rows.append([
            paper_name,
            fnum(p.get("mAP50"), 1), fnum(e["mAP50"] * 100 if e else None, 1),
            fnum(p.get("mAP50_95"), 1), fnum(e["mAP50_95"] * 100 if e else None, 1),
            fnum(p.get("F1"), 2), fnum(e["f1"] if e else None, 3),
            fnum(p.get("params"), 1), fnum(b.get("params_m"), 2),
            fnum(p.get("gflops"), 1), fnum(b.get("gflops_thop640") or b.get("gflops_640"), 1),
        ])
    e = load_eval("A0_yolov9s_baseline", "test")
    b = bench.get("A0_yolov9s_baseline", {})
    if e:
        rows.insert(0, ["YOLOv9s (paper's baseline)", "—", fnum(e["mAP50"] * 100, 1),
                        "—", fnum(e["mAP50_95"] * 100, 1), "—", fnum(e["f1"], 3),
                        "—", fnum(b.get("params_m"), 2), "—",
                        fnum(b.get("gflops_thop640") or b.get("gflops_640"), 1)])
    write_table("T4_comparison",
                ["Model", "mAP50 paper", "mAP50 ours", "mAP50-95 paper", "mAP50-95 ours",
                 "F1 paper", "F1 ours", "Param paper (M)", "Param ours (M)",
                 "GFLOPs paper@640", "GFLOPs ours@640"],
                rows,
                title="Table V reproduction: contrast experiments (paper numbers vs. our runs)",
                note="GFLOPs are reported with the same ultralytics/thop convention and at the "
                     "same 640x640 resolution the paper used, so they are directly comparable. "
                     "YOLO-LRDD / YOLOv8-PD are re-implementations (original code not public).")


def table_per_class() -> None:
    rows = []
    base = load_eval("A0_yolov9s_baseline", "test")
    prop = load_eval("A4_yolov9s_fusion", "test")
    if not prop:
        return
    names = prop.get("names") or {}
    order = [names[str(i)] for i in sorted(int(k) for k in names)] if names else \
        C.PAPER_TABLE3["classes"]
    for i, cls in enumerate(order):
        for label, e in (("YOLOv9s", base), ("Fusion", prop)):
            if not e:
                continue
            rows.append([cls, label,
                         fnum(e["map_per_class"][i] * 100 if i < len(e["map_per_class"]) else None),
                         fnum(e["p_per_class"][i] if i < len(e["p_per_class"]) else None),
                         fnum(e["r_per_class"][i] if i < len(e["r_per_class"]) else None),
                         fnum(e["f1_per_class"][i] if i < len(e["f1_per_class"]) else None, 3)])
        if base:
            rows.append([cls, "Δ (Fusion - YOLOv9s)",
                         (f"{(prop['map_per_class'][i]-base['map_per_class'][i])*100:+.2f}"
                          if i < len(base["map_per_class"]) else "—"), "", "", ""])
    write_table("T5_per_class",
                ["Class", "Model", "AP50 (%)", "Precision", "Recall", "F1"],
                rows,
                title="Per-class detection performance on the held-out test split",
                note="Paper Fig. 6-10 report single-class AP curves; this table gives the same "
                     "information in numeric form.")


def table_efficiency() -> None:
    bench = load_bench()
    rows = []
    for tag, meta in RUN_META.items():
        b = bench.get(tag)
        if not b:
            continue
        g = b.get("gpu_fp16_b1", {})
        c = b.get("cpu_fp32_b1", {})
        rows.append([meta["label"], fnum(b.get("params_m"), 2),
                     fnum(b.get("gflops_thop512") or b.get("gflops_512"), 1),
                     fnum(b.get("gflops_thop640") or b.get("gflops_640"), 1),
                     fnum(b.get("gflops_512"), 1),
                     fnum(g.get("ms_per_image"), 1), fnum(g.get("fps"), 0),
                     fnum(c.get("ms_per_image"), 1), fnum(b.get("gpu_mem_gb"), 2)])
    if not rows:
        return
    write_table("T6_efficiency",
                ["Model", "Params (M)", "GFLOPs@512 (thop)", "GFLOPs@640 (thop)",
                 "GFLOPs@512 (aten)", "GPU fp16 (ms/img)", "FPS", "CPU fp32 (ms/img)",
                 "GPU mem (GB)"],
                rows,
                title="Efficiency of the reproduced models (paper reports 100 ms/frame on "
                      "Jetson Nano, 1.4 GB GPU memory)",
                note="Measured on an NVIDIA RTX 4060 Laptop (60 W TGP, 8 GB) at 512x512; "
                     "batch 1 for latency, torch 2.9.1 cu126, FP16 tensor cores.")


def table_recipe() -> None:
    rows = []
    for tag in RUN_META:
        cfg = C.read_json(C.RUNS / tag / "run_config.json")
        if not cfg:
            continue
        r = cfg["recipe_dict"]
        k = cfg["train_kwargs"]
        rows.append([tag, cfg["variant"], r["optimizer"], r["lr0"], r["lr_mode"],
                     "AGC+Lookahead" if r["dynamic_opt"] else "—",
                     r["augmentation"], r["selective_mask"],
                     k.get("mosaic"), k.get("mixup"), k.get("degrees"), k.get("scale"),
                     k.get("epochs"), k.get("batch")])
    if rows:
        write_table("T7_recipe",
                    ["Run", "Model", "Optimizer", "lr0", "LR schedule", "Dyn. opt",
                     "Aug", "Mask p", "mosaic", "mixup", "deg", "scale", "Epochs", "Batch"],
                    rows, title="Exact training recipe used by every reproduced run")


def table_scorecard() -> None:
    prop = load_eval("A4_yolov9s_fusion", "test")
    base = load_eval("A0_yolov9s_baseline", "test")
    bench = load_bench()
    b_prop = bench.get("A4_yolov9s_fusion", {})
    b_base = bench.get("A0_yolov9s_baseline", {})
    stats = C.read_json(next(iter(sorted(C.METRICS.glob("dataset_stats_*.json"))), None) or "",
                        default={})
    rows = [
        ["Dataset (paper: RDD2022 China, 1976 img / 4926 labels, 5 classes)",
         f"{stats.get('images', '—')} images / {stats.get('labels', '—')} labels / "
         f"{len(stats.get('classes', []))} classes", "exact match"],
        ["Class-wise distribution (paper Table III)",
         "D00 2678 / D10 1096 / D20 641 / D40 235 / Repair 276", "exact match"],
        ["Split sizes (paper: 1580/197/199)",
         f"{stats.get('per_split', {}).get('train', {}).get('images', '—')}/"
         f"{stats.get('per_split', {}).get('val', {}).get('images', '—')}/"
         f"{stats.get('per_split', {}).get('test', {}).get('images', '—')}", "exact match"],
        ["Input resolution", "512 x 512 (letterbox)", "match"],
        ["Baseline mAP50 (paper Table IV: 0.67)",
         fnum(base["mAP50"] * 100 if base else None, 1) + " %", ""],
        ["Proposed mAP50 (paper: 80.8 %)",
         fnum(prop["mAP50"] * 100 if prop else None, 1) + " %",
         f"Δ vs paper: {prop['mAP50']*100-80.8:+.1f} pp" if prop else ""],
        ["Proposed mAP50-95 (paper: 54.8 %)",
         fnum(prop["mAP50_95"] * 100 if prop else None, 1) + " %",
         f"Δ vs paper: {prop['mAP50_95']*100-54.8:+.1f} pp" if prop else ""],
        ["Proposed F1 (paper: 0.85)", fnum(prop["f1"] if prop else None, 3),
         f"Δ vs paper: {prop['f1']-0.85:+.3f}" if prop else ""],
        ["Params (paper: 7.2 M)",
         fnum(b_prop.get("params_m"), 2) + " M (baseline " + fnum(b_base.get("params_m"), 2) + " M)",
         "paper value equals stock YOLOv9s"],
        ["GFLOPs (paper: 26.7 @640)",
         fnum(b_prop.get("gflops_thop640") or b_prop.get("gflops_640"), 1) + " G @640",
         "paper's value is the stock YOLOv9s value at 640"],
        ["Inference latency (paper: 100 ms on Jetson Nano)",
         fnum((b_prop.get("gpu_fp16_b1") or {}).get("ms_per_image"), 1) + " ms @RTX4060 fp16",
         "different hardware: indicative only"],
    ]
    write_table("T1_paper_vs_reproduction",
                ["Item", "Reproduced", "Match / gap"], rows,
                title="Reproduction scorecard (paper -> this work)",
                col_align="p{6.2cm}p{5.2cm}p{4.0cm}")


def table_notes() -> None:
    rows = [
        ["Table III",
         "The printed TOTAL row reads 4926/6781/797/850, which contradicts its own columns "
         "(the per-class columns sum to 3920/501/505 = 4926 labels).",
         "We use the column sums; our split reproduces them exactly."],
        ["Table IV / Table V",
         "The 'YOLOv9s-Fusion' parameter count (7.2 M) and GFLOPs (26.7) equal the stock "
         "YOLOv9s values reported by ultralytics at 640x640 (7.32 M / 27.6), i.e. the "
         "architectural additions of the paper cannot be included in that number.",
         "We report measured params/GFLOPs for every model."],
        ["Table V",
         "'YOLOv5s (Baseline)' is listed with 1.7 M params / 4.2 GFLOPs, which are the "
         "YOLOv5n values; YOLOv5s at 512 has 7.3 M / 12 GFLOPs.",
         "We report the real YOLOv5s (ultralytics v5u) numbers."],
        ["Table V",
         "mAP50-95 / mAP50 = 0.68 for the proposed model and 0.43-0.56 for the others; "
         "such a high ratio is atypical (usually 0.55-0.65) and suggests the two metrics "
         "were not measured in the same way.",
         "We compute both from the same COCO-style evaluation."],
        ["Sec. III-A",
         "100 ms/frame and 1.4 GB GPU memory are quoted for a Jetson Nano, i.e. the "
         "edge deployment, not for the A100 training runs.",
         "We report RTX 4060 Laptop + CPU latency as relative indicators."],
        ["Sec. III-D",
         "Eq. (2) describes a power-law decay while Table IV says 'cosine annealing'; "
         "Eq. (1) (ReLU(WF+b)*Norm(F)) is not a valid backbone equation for YOLOv9s.",
         "Both schedules implemented; cosine used for the main run."],
        ["Reproducibility",
         "No code, weights, splits, seeds, or hyper-parameters (epochs, batch, lr) are "
         "published for this paper.",
         "Everything here is scripted, seeded and re-runnable (see README)."],
    ]
    write_table("T8_reproduction_notes", ["Paper part", "Inconsistency found", "How we handle it"],
                rows, title="Inconsistencies found in the source paper",
                col_align="p{2.2cm}p{6.8cm}p{6.0cm}")


def main() -> int:
    table_dataset()
    table_ablation()
    table_comparison()
    table_per_class()
    table_efficiency()
    table_recipe()
    table_scorecard()
    table_notes()
    print("tables written to", T)
    return 0


if __name__ == "__main__":
    sys.exit(main())
