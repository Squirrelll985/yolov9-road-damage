#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Faster-RCNN baseline (paper Table V row 5).

torchvision ``fasterrcnn_resnet50_fpn_v2`` (COCO-pretrained, 137 M parameters - the paper
reports 137.1 M / 370.2 GFLOPs) fine-tuned on the same 512x512 split as every other model,
then evaluated with :mod:`src.eval_coco` because ultralytics cannot evaluate a foreign
detector.

Usage:
    python src/train_frcnn.py --epochs 15 --batch 4 [--tag C5_fasterrcnn]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import common as C            # noqa: E402
from src.eval_coco import evaluate     # noqa: E402

DATA = C.DATA_PROC / "rdd2022_china_motorbike_512"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class RDDDataset(Dataset):
    def __init__(self, split: str, train: bool = False):
        self.root = DATA
        self.train = train
        self.items = sorted((self.root / "images" / split).glob("*.jpg"))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p = self.items[i]
        img = C.imread_u(p)                       # BGR
        img = np.ascontiguousarray(img[:, :, ::-1])  # RGB
        h, w = img.shape[:2]
        boxes, labels = [], []
        for line in (self.root / "labels" / p.parent.name / (p.stem + ".txt")).read_text().splitlines():
            t = line.split()
            if len(t) < 5:
                continue
            c, x, y, bw, bh = int(t[0]), *map(float, t[1:5])
            boxes.append([(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])
            labels.append(c + 1)                  # 0 = background
        t_img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        if self.train and torch.rand(1).item() < 0.5:   # horizontal flip
            t_img = torch.flip(t_img, dims=[2])
            if len(target["boxes"]):
                x1 = target["boxes"][:, 0].clone()
                x2 = target["boxes"][:, 2].clone()
                target["boxes"][:, 0] = w - x2
                target["boxes"][:, 2] = w - x1
        return t_img, target, str(p)


def collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch], [b[2] for b in batch]


def build_model(n_classes: int):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = fasterrcnn_resnet50_fpn_v2(weights="DEFAULT", weights_backbone="DEFAULT",
                                       min_size=512, max_size=512, box_score_thresh=0.01)
    in_feat = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_feat, n_classes)
    return model


@torch.no_grad()
def collect(model, loader, device, score_thr=0.001):
    preds, gts = [], []
    model.eval()
    for imgs, targets, _paths in loader:
        imgs = [i.to(device) for i in imgs]
        outs = model(imgs)
        for out, tgt in zip(outs, targets):
            keep = out["scores"] >= score_thr
            out = {k: v[keep].cpu().numpy() for k, v in out.items()}
            preds.append([(int(c) - 1, *b.tolist(), float(s)) for b, c, s in
                          zip(out["boxes"], out["labels"], out["scores"])])
            gts.append([(int(c) - 1, *b.tolist()) for b, c in
                        zip(tgt["boxes"].numpy(), tgt["labels"].numpy())])
    return preds, gts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="C5_fasterrcnn")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    C.seed_everything(0)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    run_dir = C.RUNS / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)

    tr = RDDDataset("train", train=True)
    va = RDDDataset("val")
    te = RDDDataset("test")
    dl_tr = DataLoader(tr, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                       collate_fn=collate, drop_last=True)
    dl_va = DataLoader(va, batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=collate)
    dl_te = DataLoader(te, batch_size=1, shuffle=False, num_workers=args.workers, collate_fn=collate)

    model = build_model(6).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    C.log(f"Faster-RCNN params {n_params/1e6:.1f} M")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    log = []
    best_map = -1
    for ep in range(args.epochs):
        model.train()
        t0, running = time.time(), 0.0
        for imgs, targets, _ in dl_tr:
            imgs = [i.to(device) for i in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss_dict = model(imgs, targets)
                loss = sum(loss_dict.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            running += float(loss.detach())
        sched.step()

        preds, gts = collect(model, dl_va, device)
        m = evaluate(preds, gts, 5)
        rec = dict(epoch=ep + 1, loss=round(running / max(len(dl_tr), 1), 4),
                   val_mAP50=round(m["mAP50"], 4), val_mAP50_95=round(m["mAP50_95"], 4),
                   seconds=round(time.time() - t0, 1))
        log.append(rec)
        C.log(f"epoch {ep+1}/{args.epochs} loss={rec['loss']} "
              f"val mAP50={rec['val_mAP50']} mAP50-95={rec['val_mAP50_95']} ({rec['seconds']}s)")
        if m["mAP50_95"] > best_map:
            best_map = m["mAP50_95"]
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "args": vars(args)},
                       run_dir / "best.pt")
            C.write_json(run_dir / "val_metrics.json", m)

    # final test evaluation with the best checkpoint
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    preds, gts = collect(model, dl_te, device)
    test_m = evaluate(preds, gts, 5)
    C.write_json(run_dir / "eval_frcnn.json",
                 dict(tag=args.tag, params=n_params, epochs=args.epochs, log=log,
                      splits=dict(test=test_m)))
    C.write_json(C.METRICS / f"eval_{args.tag}.json",
                 dict(tag=args.tag, splits=dict(test=test_m,
                                                val=C.read_json(run_dir / "val_metrics.json", default={}))))
    C.log(f"test mAP50={test_m['mAP50']:.4f} mAP50-95={test_m['mAP50_95']:.4f}")
    (run_dir / ".done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
