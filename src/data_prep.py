#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the paper's experimental dataset from the raw RDD2022 China annotations.

Reproduction protocol (paper Sec. III-C):
    * China subset of RDD2022 (paper: 1976 images, 4926 instances, 5 classes)
    * every image standardised to 512 x 512
    * random 80 / 10 / 10 train / val / test split  (paper: 1580 / 197 / 199)
    * class-wise stratification so that the per-split label counts follow the same
      proportions as paper Table III

The script is source agnostic: it reads either a YOLO-format tree (``images/`` +
``labels/`` with .txt files) or a Pascal-VOC tree (``*.xml`` + ``*.jpg``), and it
auto-detects the class names, so both the 4-class HF export and the 5-class
CRDDC'2022 release (which additionally contains ``Repair``) work unchanged.

Outputs
    data/processed/<tag>/images/{train,val,test}/*.jpg     512x512 letterboxed
    data/processed/<tag>/labels/{train,val,test}/*.txt     YOLO, re-derived boxes
    configs/data_<tag>.yaml                               ultralytics data file
    results/tables/T3_dataset_reproduction.{csv,md}        paper Table III vs ours
    results/metrics/dataset_stats_<tag>.json               full statistics
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common as C  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------------------------------------------------------------------
# raw data discovery
# --------------------------------------------------------------------------------------
def _class_key(name: str) -> str:
    return C.CLASS_ALIASES.get(str(name).strip().lower(), str(name).strip())


def find_yolo_samples(root: Path):
    """Return [(img_path, lbl_path, split_hint)] for a YOLO-format tree."""
    samples = []
    imgs = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    for img in imgs:
        # locate the label: replace the last "images" path component with "labels"
        parts = list(img.parts)
        lbl = None
        for i in range(len(parts) - 1, -1, -1):
            if parts[i] in ("images", "image", "JPEGImages"):
                cand = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
                if cand.exists():
                    lbl = cand
                    break
        if lbl is None:
            cand = img.with_suffix(".txt")
            cand = cand if cand.exists() else img.parent / "labels" / (img.stem + ".txt")
            lbl = cand if cand.exists() else None
        if lbl is None:
            continue
        hint = next((s for s in ("train", "trainval", "val", "valid", "test") if s in parts), "train")
        samples.append((img, lbl, "val" if hint == "valid" else hint))
    return sorted(samples)


def parse_yolo_label(path: Path, nc: int):
    boxes = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            t = line.split()
            if len(t) < 5:
                continue
            try:
                c = int(float(t[0]))
                x, y, w, h = (float(v) for v in t[1:5])
            except ValueError:
                continue
            if c < 0 or c >= nc:
                continue
            boxes.append((c, x, y, w, h))
    return boxes


def find_voc_samples(root: Path):
    out = []
    for xml in root.rglob("*.xml"):
        img = None
        for ext in IMG_EXTS:
            cand = xml.with_suffix(ext)
            if cand.exists():
                img = cand
                break
        if img is None:
            continue
        parts = list(xml.parts)
        hint = next((s for s in ("train", "trainval", "val", "valid", "test") if s in parts), "train")
        out.append((img, xml, "val" if hint == "valid" else hint))
    return sorted(out)


def parse_voc_label(path: Path):
    """Return (width, height, [(class_name, x1, y1, x2, y2)])."""
    tree = ET.parse(path)
    r = tree.getroot()
    w = int(float(r.findtext("size/width", "0")))
    h = int(float(r.findtext("size/height", "0")))
    objs = []
    for obj in r.findall("object"):
        name = _class_key(obj.findtext("name", ""))
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x1 = float(bb.findtext("xmin", "0")); y1 = float(bb.findtext("ymin", "0"))
        x2 = float(bb.findtext("xmax", "0")); y2 = float(bb.findtext("ymax", "0"))
        objs.append((name, x1, y1, x2, y2))
    return w, h, objs


# --------------------------------------------------------------------------------------
# 512x512 letterbox
# --------------------------------------------------------------------------------------
def letterbox_boxes(boxes, w: int, h: int, dst: int = 512):
    """Normalised xywh -> letterboxed pixel boxes -> normalised xywh at dst x dst."""
    r = min(dst / w, dst / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (dst - nw) / 2.0, (dst - nh) / 2.0
    out = []
    for c, x, y, bw, bh in boxes:
        px, py = x * w * r + dw, y * h * r + dh
        pw, ph = bw * w * r, bh * h * r
        out.append((c, px / dst, py / dst, pw / dst, ph / dst))
    return out, (r, dw, dh, nw, nh)


def voc_to_yolo(objs, w, h, class_to_idx):
    boxes = []
    for name, x1, y1, x2, y2 in objs:
        if name not in class_to_idx:
            continue
        cx = (x1 + x2) / 2.0 / w
        cy = (y1 + y2) / 2.0 / h
        bw = (x2 - x1) / w
        bh = (y2 - y1) / h
        if bw <= 0 or bh <= 0:
            continue
        boxes.append((class_to_idx[name], cx, cy, bw, bh))
    return boxes


# --------------------------------------------------------------------------------------
# stratified split (paper Table III proportions)
# --------------------------------------------------------------------------------------
def stratified_split(counts: np.ndarray, ratios=(0.8, 0.1, 0.1), seed: int = 42, iters: int = 4000):
    """Assign every image to train/val/test so that per-class label counts follow `ratios`.

    `counts` is an (N, C) matrix of per-image label counts.  A greedy construction is
    followed by a local-search refinement that swaps single images between splits while
    the weighted squared deviation from the target drops.
    """
    N, ncls = counts.shape
    ratios = np.asarray(ratios, dtype=np.float64)
    ratios = ratios / ratios.sum()
    total = counts.sum(axis=0)
    targets = ratios[None, :] * total[:, None]          # (C, 3)
    img_targets = ratios * N
    w = np.where(total > 0, 1.0 / np.maximum(total, 1), 0.0)

    def cost(counts_s, img_counts):
        c = ((counts_s.T - targets) / np.maximum(targets, 1e-9)) ** 2      # (C,3)
        ci = ((img_counts - img_targets) / np.maximum(img_targets, 1e-9)) ** 2
        return float((c * w[:, None]).sum() + ci.sum())

    rng = np.random.default_rng(seed)
    order = np.lexsort((counts.sum(1), counts @ (1.0 / np.maximum(total, 1))))[::-1]
    assign = np.zeros(N, dtype=np.int64)
    counts_s = np.zeros((ncls, 3))
    img_counts = np.zeros(3)
    for i in order:
        best, best_c = 0, None
        for s in range(3):
            c_try = counts_s.copy(); c_try[:, s] += counts[i]
            i_try = img_counts.copy(); i_try[s] += 1
            cst = cost(c_try, i_try)
            if best_c is None or cst < best_c:
                best, best_c = s, cst
        assign[i] = best
        counts_s[:, best] += counts[i]
        img_counts[best] += 1

    cur = cost(counts_s, img_counts)
    for _ in range(iters):                                   # local search
        i = int(rng.integers(N))
        s_old = assign[i]
        s_new = int(rng.integers(3))
        if s_new == s_old:
            continue
        c_try = counts_s.copy()
        c_try[:, s_old] -= counts[i]; c_try[:, s_new] += counts[i]
        i_try = img_counts.copy(); i_try[s_old] -= 1; i_try[s_new] += 1
        cst = cost(c_try, i_try)
        if cst < cur - 1e-12:
            assign[i] = s_new
            counts_s, img_counts, cur = c_try, i_try, cst
    return assign, counts_s, cur


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def exact_stratified_split(counts: np.ndarray, class_names, img_ratios=(0.8, 0.1, 0.1),
                           seed: int = 42, iters: int = 3_000_000, time_budget: float = 240.0):
    """Partition the images so that the *integer* per-class/per-split label counts equal
    paper Table III exactly (and the image counts equal 1580 / 197 / 199).

    Uses a greedy start followed by move/swap local search on an L1 objective.  Returns
    (assign, split_counts, image_counts, residual).
    """
    import time as _time

    N, ncls = counts.shape
    tgt_lbl = np.zeros((ncls, 3), dtype=np.int64)
    for ci, name in enumerate(class_names):
        if name in C.PAPER_TABLE3["splits"]:
            tgt_lbl[ci] = C.PAPER_TABLE3["splits"][name]
    tgt_img = np.asarray(C.PAPER_TABLE3["split_images"], dtype=np.int64)

    rng = np.random.default_rng(seed)
    order = np.lexsort((counts.sum(1), counts @ (1.0 / np.maximum(tgt_lbl.sum(1), 1))))[::-1]
    assign = np.zeros(N, dtype=np.int64)
    cs = np.zeros((ncls, 3), dtype=np.int64)
    ic = np.zeros(3, dtype=np.int64)
    for i in order:
        best, best_cost = 0, None
        for s in range(3):
            c_try = cs.copy(); c_try[:, s] += counts[i].astype(np.int64)
            i_try = ic.copy(); i_try[s] += 1
            cost = np.abs(c_try - tgt_lbl).sum() + 2 * np.abs(i_try - tgt_img).sum()
            if best_cost is None or cost < best_cost:
                best, best_cost = s, cost
        assign[i] = best
        cs[:, best] += counts[i].astype(np.int64)
        ic[best] += 1

    def total_cost(cs, ic):
        return int(np.abs(cs - tgt_lbl).sum() + 2 * np.abs(ic - tgt_img).sum())

    cur = total_cost(cs, ic)
    t0 = _time.time()
    best_assign, best_cost = assign.copy(), cur
    for it in range(iters):
        if cur == 0:
            break
        if (it & 8191) == 0 and _time.time() - t0 > time_budget:
            break
        i = int(rng.integers(N)); s_old = int(assign[i])
        s_new = int(rng.integers(3))
        if s_new == s_old:
            continue
        d = counts[i].astype(np.int64)
        cs[:, s_old] -= d; cs[:, s_new] += d
        ic[s_old] -= 1; ic[s_new] += 1
        c_new = total_cost(cs, ic)
        if c_new <= cur:
            assign[i] = s_new; cur = c_new
            if cur < best_cost:
                best_cost, best_assign = cur, assign.copy()
        else:
            cs[:, s_new] -= d; cs[:, s_old] += d
            ic[s_new] -= 1; ic[s_old] += 1
    # recompute exact counters for the returned assignment
    cs = np.zeros((ncls, 3), dtype=np.int64)
    ic = np.zeros(3, dtype=np.int64)
    for i in range(N):
        s = int(best_assign[i])
        cs[:, s] += counts[i].astype(np.int64); ic[s] += 1
    return best_assign, cs, ic, total_cost(cs, ic)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="raw dataset root")
    ap.add_argument("--tag", default="rdd2022_china_512")
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--subset", type=int, default=0,
                    help="keep only N images (paper used 1976); 0 = use everything")
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--exact-split", action="store_true",
                    help="force the integer per-class split counts of paper Table III")
    ap.add_argument("--drop-single-repair", type=int, default=0,
                    help="drop N images that contain exactly one Repair box (paper: 1976 vs 1977)")
    args = ap.parse_args()

    C.seed_everything(args.seed)
    src = Path(args.src)
    ratios = tuple(float(x) for x in args.ratios.split(","))
    out_root = C.DATA_PROC / args.tag
    if out_root.exists():
        shutil.rmtree(out_root)
    for s in ("train", "val", "test"):
        (out_root / "images" / s).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / s).mkdir(parents=True, exist_ok=True)

    # ---------------- discover raw samples -------------------------------------------
    yolo = find_yolo_samples(src)
    voc = find_voc_samples(src) if not yolo else []
    C.log(f"source {src}: {len(yolo)} YOLO pairs, {len(voc)} VOC pairs")

    if yolo:
        # class names from an adjacent data.yaml / classes.txt, else 4-class RDD default
        names = None
        for cand in list(src.rglob("data.yaml")) + list(src.rglob("classes.txt")) + list(src.rglob("*.names")):
            txt = "".join(open(cand, encoding="utf-8", errors="ignore").readlines())
            found = []
            for line in txt.splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if ":" in line and not line.lower().endswith((".jpg", ".png")):
                    idx, nm = line.split(":", 1)
                    if idx.strip().isdigit():
                        found.append((int(idx.strip()), _class_key(nm.split("#")[0].strip())))
            if found:
                found.sort()
                names = [nm for _i, nm in found]
                C.log(f"class names from {cand.name}: {names}")
                break
        if names is None:
            ncls = 0
            for _img, lbl, _h in yolo[:2000]:
                for line in open(lbl, encoding="utf-8", errors="ignore"):
                    t = line.split()
                    if t:
                        ncls = max(ncls, int(float(t[0])) + 1)
            default5 = ["D00", "D10", "D20", "D40", "Repair"]
            names = default5[:ncls] if ncls <= 5 else [f"C{i}" for i in range(ncls)]
            C.log(f"class names inferred from label ids: {names}")
        nc = len(names)
        samples, counts = [], []
        for img, lbl, hint in yolo:
            boxes = parse_yolo_label(lbl, nc)
            vec = np.zeros(nc)
            for c, *_ in boxes:
                vec[c] += 1
            samples.append(dict(img=img, lbl=lbl, boxes=boxes, hint=hint, counts=vec))
            counts.append(vec)
    else:
        if not voc:
            C.log("ERROR: no annotation files found")
            return 1
        class_names = sorted({_class_key(o[0]) for _img, xml, _h in voc for o in [parse_voc_label(xml)[1]] for o in o[2]})
        order = [c for c in ["D00", "D10", "D20", "D40", "Repair"] if c in class_names] + \
                [c for c in class_names if c not in ("D00", "D10", "D20", "D40", "Repair")]
        names = order
        class_to_idx = {n: i for i, n in enumerate(names)}
        nc = len(names)
        samples, counts = [], []
        for img, xml, hint in voc:
            w, h, objs = parse_voc_label(xml)
            if not w or not h:
                im = C.imread_u(img); h, w = im.shape[:2]
            boxes = voc_to_yolo(objs, w, h, class_to_idx)
            vec = np.zeros(nc)
            for c, *_ in boxes:
                vec[c] += 1
            samples.append(dict(img=img, lbl=xml, boxes=boxes, hint=hint, counts=vec, size=(w, h)))
            counts.append(vec)
        C.log(f"class names from VOC: {names}")

    counts = np.asarray(counts, dtype=np.float64)
    raw_class_totals = {names[i]: int(counts[:, i].sum()) for i in range(nc)}
    C.log(f"raw pool: {len(samples)} images, {int(counts.sum())} labels {raw_class_totals}")

    # ---------------- paper protocol: drop the one extra single-Repair image ---------
    if args.drop_single_repair and "Repair" in names:
        ri = names.index("Repair")
        cands = [k for k, s in enumerate(samples)
                 if len(s["boxes"]) == 1 and int(s["boxes"][0][0]) == ri]
        cands = sorted(cands, key=lambda k: samples[k]["img"].name)
        if len(cands) < args.drop_single_repair:
            C.log(f"WARNING: only {len(cands)} single-Repair images found, "
                  f"cannot drop {args.drop_single_repair}")
        drop = set(cands[:args.drop_single_repair])
        for k in sorted(drop):
            C.log(f"drop (paper protocol): {samples[k]['img'].name}")
        keep = [k for k in range(len(samples)) if k not in drop]
        samples = [samples[k] for k in keep]
        counts = counts[keep]
        C.log(f"after drop: {len(samples)} images, {int(counts.sum())} labels")

    # ---------------- optional subset (emulate the paper's 1976 images) --------------
    if args.subset and args.subset < len(samples):
        # keep the subset whose class distribution best matches the paper's Table III
        target = np.array([C.PAPER_TABLE3["labels"].get(n, 0) for n in names], dtype=np.float64)
        have = counts.sum(axis=0)
        if target.sum() > 0:
            ratio = np.where(have > 0, target[:len(have)] / np.maximum(have, 1e-9), 1.0)
        else:
            ratio = np.r_[np.ones(nc)]
        ratio = np.clip(ratio / np.mean(ratio), 0.2, 5.0)
        weights = np.exp((counts * np.log(np.maximum(ratio, 1e-6))).sum(1))
        p = weights / weights.sum()
        keep = np.random.default_rng(args.seed).choice(len(samples), size=args.subset, replace=False, p=p)
        samples = [samples[i] for i in keep]
        counts = counts[keep]
        C.log(f"subset -> {len(samples)} images, {int(counts.sum())} labels")

    # ---------------- stratified split ----------------------------------------------
    if args.exact_split:
        assign, split_counts, split_imgs, residual = exact_stratified_split(
            counts, names, ratios, args.seed)
        C.log(f"exact split: labels {split_counts.astype(int).tolist()} "
              f"images {split_imgs.tolist()} residual={residual}")
    else:
        assign, split_counts, cost = stratified_split(counts, ratios=ratios, seed=args.seed)
        split_imgs = np.bincount(assign, minlength=3)
        residual = None
        C.log(f"split labels {split_counts.astype(int).tolist()}  (cost={cost:.4f})")
    split_names = np.array(["train", "val", "test"])

    # ---------------- write 512x512 dataset -----------------------------------------
    stats = defaultdict(lambda: defaultdict(int))
    n_written, n_skipped = 0, 0
    for k, s in enumerate(samples):
        img_path = s["img"]
        im = C.imread_u(img_path)
        if im is None:
            n_skipped += 1
            continue
        h0, w0 = im.shape[:2]
        r = min(args.imgsz / w0, args.imgsz / h0)
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
        im_res = cv2.resize(im, (nw, nh), interpolation=interp)
        canvas = np.full((args.imgsz, args.imgsz, 3), 114, dtype=np.uint8)
        dw, dh = (args.imgsz - nw) // 2, (args.imgsz - nh) // 2
        canvas[dh:dh + nh, dw:dw + nw] = im_res

        boxes = s["boxes"]
        if "size" not in s:  # YOLO source: boxes are already normalised
            boxes_px = [(c, x * w0, y * h0, bw * w0, bh * h0) for c, x, y, bw, bh in boxes]
            boxes = [(c, x / w0, y / h0, bw / w0, bh / h0) for c, x, y, bw, bh in boxes_px]
        norm_boxes, _ = letterbox_boxes(boxes, w0, h0, args.imgsz)

        split = split_names[assign[k]]
        stem = img_path.stem
        ok = C.imwrite_u(out_root / "images" / split / f"{stem}.jpg", canvas, args.jpeg_quality)
        if not ok:
            n_skipped += 1
            continue
        with open(out_root / "labels" / split / f"{stem}.txt", "w", encoding="utf-8") as f:
            for c, x, y, bw, bh in norm_boxes:
                f.write(f"{int(c)} {x:.6f} {y:.6f} {bw:.6f} {bh:.6f}\n")
        n_written += 1
        stats[split]["images"] += 1
        stats[split]["labels"] += len(norm_boxes)
        for c in norm_boxes:
            stats[split][names[int(c[0])]] += 1

    C.log(f"wrote {n_written} images ({n_skipped} unreadable) -> {out_root}")

    # ---------------- data yaml ------------------------------------------------------
    yaml_path = C.CONFIGS / f"data_{args.tag}.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"# generated by src/data_prep.py from {src}\n")
        f.write(f"path: {out_root.as_posix()}\n")
        f.write("train: images/train\nval: images/val\ntest: images/test\n")
        f.write(f"nc: {nc}\nnames:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")
    C.log(f"data yaml -> {yaml_path}")

    # ---------------- statistics / Table III ----------------------------------------
    rows = []
    tot_labels = sum(stats[s]["labels"] for s in split_names)
    for i, n in enumerate(names):
        rows.append(dict(
            Class=n,
            Labels=int(counts[:, i].sum()),
            Train=stats["train"][n], Val=stats["val"][n], Test=stats["test"][n],
            Paper_Labels=C.PAPER_TABLE3["labels"].get(n, ""),
            Paper_Train=C.PAPER_TABLE3["splits"].get(n, ("", "", ""))[0],
            Paper_Val=C.PAPER_TABLE3["splits"].get(n, ("", "", ""))[1],
            Paper_Test=C.PAPER_TABLE3["splits"].get(n, ("", "", ""))[2],
        ))
    csv_path = C.TABLES / f"T3_dataset_reproduction_{args.tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
        wr.writerow(dict(Class="TOTAL", Labels=tot_labels,
                         Train=stats["train"]["labels"], Val=stats["val"]["labels"],
                         Test=stats["test"]["labels"],
                         Paper_Labels=sum(C.PAPER_TABLE3["labels"].values()),
                         Paper_Train=3920, Paper_Val=501, Paper_Test=505))

    totals = sum(C.PAPER_TABLE3["labels"].values())
    md = ["| Class | Labels | Train | Val | Test | Paper labels | Paper T/V/Te |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| {Class} | {Labels} | {Train} | {Val} | {Test} | {Paper_Labels} | "
                  "{Paper_Train}/{Paper_Val}/{Paper_Test} |".format(**r))
    md.append(f"| **Total** | **{tot_labels}** | **{stats['train']['labels']}** | "
              f"**{stats['val']['labels']}** | **{stats['test']['labels']}** | **{totals}** | "
              f"**3920/501/505** |")
    md.append("")
    md.append(f"Images: {stats['train']['images']} / {stats['val']['images']} / "
              f"{stats['test']['images']} (total {n_written}); paper 1580 / 197 / 199 (total 1976).")
    (C.TABLES / f"T3_dataset_reproduction_{args.tag}.md").write_text("\n".join(md), encoding="utf-8")

    C.write_json(C.METRICS / f"dataset_stats_{args.tag}.json", dict(
        tag=args.tag, source=str(src), imgsz=args.imgsz, classes=names,
        images=n_written, labels=tot_labels,
        per_class_total={n: int(counts[:, i].sum()) for i, n in enumerate(names)},
        per_split={s: dict(stats[s]) for s in split_names},
        paper_table3=C.PAPER_TABLE3, ratios=ratios, seed=args.seed,
    ))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
