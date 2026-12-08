#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train one reproduction experiment (baseline / ablation step / proposed model).

The script wraps ultralytics' ``DetectionTrainer`` and adds exactly the ingredients the
paper lists in Sec. III-D and Table IV:

    optimizer  : SGD (baseline)  |  AdamW + AGC + Lookahead (dynamic)
    LR         : linear (baseline) | cosine annealing with adaptive plateau decay
    augment    : standard (crop/flip/colour) | advanced (mosaic, mixup, rotate, scale,
                 shear, colour jitter) + selective masking, Eq. (3)

Usage
    python src/train.py --variant yolov9s --recipe standard --tag A0_yolov9s_baseline
    python src/train.py --variant yolov9s_fusion --recipe advanced --epochs 120 \
                        --tag A4_yolov9s_fusion
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import common as C            # noqa: E402
from src.models.build import build_model, summary, PRETRAINED_FOR   # noqa: E402
from src.models.pretrained import transfer_weights  # noqa: E402
from src.optim.recipe import AGC, Lookahead, DynamicLR, RECIPES  # noqa: E402
from src.models import parser as _P  # noqa: E402

_P.patch()  # make Fusion layers resolvable by ultralytics' model builder

from ultralytics import YOLO                        # noqa: E402
from ultralytics.models.yolo.detect import DetectionTrainer  # noqa: E402
from ultralytics.utils.downloads import attempt_download_asset  # noqa: E402

COCO_YOLOV9S = "yolov9s.pt"


def resolve_coco_weights(name: str = COCO_YOLOV9S) -> str:
    """Prefer a locally downloaded COCO checkpoint (see tools/fetch_weights.py)."""
    local = C.ROOT / "weights" / name
    if local.exists():
        return str(local)
    try:
        return attempt_download_asset(name)
    except Exception as exc:  # pragma: no cover - offline fallback
        raise SystemExit(
            f"COCO weights {name} not found in {local} and download failed ({exc}).\n"
            f"Run: python tools/fetch_weights.py"
        ) from exc


# --------------------------------------------------------------------------------------
# custom trainer
# --------------------------------------------------------------------------------------
class FusionTrainer(DetectionTrainer):
    """Detection trainer with the paper's optimizer / LR / masking recipe."""

    recipe = RECIPES["standard"]           # set by main() before .train()
    variant = "yolov9s"

    # ---------------- bounds ----------------
    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        p = getattr(self.recipe, "selective_mask", 0.0)
        if mode == "train" and p and p > 0:
            from src.models.fusion_modules import SelectiveMask

            tr = ds.transforms.transforms
            idx = next((i for i, t in enumerate(tr) if type(t).__name__ == "Format"), len(tr))
            tr.insert(idx, SelectiveMask(p=p, seed=int(getattr(self.args, "seed", 0))))
            self._mask_injected = True
        return ds

    # ---------------- optimizer / LR ----------------
    def _setup_scheduler(self):
        if self.recipe.lr_mode == "linear":
            return super()._setup_scheduler()
        self.dyn_lr = DynamicLR(
            epochs=self.epochs, lrf=self.args.lrf, mode=self.recipe.lr_mode,
            patience=max(10, int(self.epochs * 0.12)), decay=0.5,
        )
        self.lf = lambda epoch: self.dyn_lr.factor(epoch)  # noqa: E731
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)
        self._dyn_notified = False

    def _setup_train(self, world_size):
        super()._setup_train(world_size)
        self.agc = AGC(clipping=0.01) if self.recipe.dynamic_opt else None
        self.agc_start_epoch = 3  # AGC only after the warm-up epochs
        self.lookahead = Lookahead(self.model, k=5, alpha=0.5) if self.recipe.dynamic_opt else None
        self.add_callback("on_fit_epoch_end", self._notify_dynamic_lr)

    def _notify_dynamic_lr(self, trainer):
        if getattr(self, "dyn_lr", None) is None:
            return
        fit = float(getattr(trainer, "fitness", 0.0) or 0.0)
        dyn = self.dyn_lr.notify(fit)
        self._last_dyn = dyn
        C.log(f"[dynamic-lr] fitness={fit:.4f} dyn_factor={dyn:.3f} "
              f"agc_clipped={getattr(self, '_agc_frac', 0.0):.3f} "
              f"lr={[round(g['lr'], 6) for g in self.optimizer.param_groups]}")

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        if self.agc is not None and self.epoch >= self.agc_start_epoch:
            self._agc_frac = self.agc(self.model)      # unit-wise adaptive clipping
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)
        if self.lookahead is not None and self.lookahead.update(self.model):
            if self.ema:
                self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names"])



# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _yaml_hash(variant: str) -> str:
    import hashlib

    cfg = C.CONFIGS / "models" / f"{variant}.yaml"
    return hashlib.md5(cfg.read_bytes()).hexdigest()


def make_init_ckpt(variant: str, nc: int, out: Path) -> Path:
    """Build `variant` and warm-start it from COCO YOLOv9s, then save an ultralytics ckpt."""
    h = _yaml_hash(variant)
    if out.exists():
        try:
            old = torch.load(out, map_location="cpu", weights_only=False).get("_yaml_hash")
        except Exception:
            old = None
        if old == h:
            C.log(f"init checkpoint exists and matches current yaml: {out}")
            return out
        C.log(f"init checkpoint stale (yaml changed) -> rebuilding {out}")
    weight = resolve_coco_weights(PRETRAINED_FOR.get(variant, COCO_YOLOV9S))
    C.log(f"COCO weights: {weight}")
    model = build_model(variant, nc=nc, verbose=False)
    report = transfer_weights(model, weight)
    ckpt = {
        "model": model,
        "epoch": -1,
        "best_fitness": None,
        "optimizer": None,
        "train_args": {},
        "date": datetime.now().isoformat(),
        "version": "8.3.40",
        "_init_report": report,
        "_yaml_hash": h,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    C.write_json(out.with_suffix(".report.json"), report)
    C.log(f"wrote {out} ({report['copied_ratio']*100:.1f}% of params warm-started)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="yolov9s_fusion")
    ap.add_argument("--recipe", default="advanced", choices=sorted(RECIPES))
    ap.add_argument("--data", default=str(C.CONFIGS / "data_rdd2022_china_motorbike_512.yaml"))
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--extra", default="{}", help="JSON dict of extra ultralytics args")
    args = ap.parse_args()

    C.seed_everything(args.seed)
    recipe = RECIPES[args.recipe]
    nc = 5
    data_yaml = Path(args.data)
    if data_yaml.exists():
        import yaml as _y
        with open(data_yaml, encoding="utf-8") as f:
            nc = int(_y.safe_load(f)["nc"])

    run_dir = C.RUNS / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1) initial weights (COCO warm start for every variant, identical protocol)
    if args.no_pretrained:
        init = str(C.CONFIGS / "models" / f"{args.variant}.yaml")
        C.log(f"training from scratch ({init})")
    elif args.variant in ("yolov9s", "yolov8n", "yolov5su"):
        init = resolve_coco_weights(PRETRAINED_FOR.get(args.variant, COCO_YOLOV9S))
    else:
        init = str(make_init_ckpt(args.variant, nc, C.RUNS / "_init" / f"{args.variant}_coco.pt"))

    # 2) recipe plumbing
    FusionTrainer.recipe = recipe
    FusionTrainer.variant = args.variant
    train_kwargs = dict(
        data=str(data_yaml), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        workers=args.workers, patience=args.patience, seed=args.seed, deterministic=True,
        optimizer=recipe.optimizer, lr0=recipe.lr0, lrf=recipe.lrf, momentum=recipe.momentum,
        weight_decay=recipe.weight_decay, cos_lr=False, warmup_epochs=3.0, warmup_momentum=0.8,
        warmup_bias_lr=(0.1 if recipe.optimizer.upper() == "SGD" else 0.0),
        box=7.5, cls=0.5, dfl=1.5,
        val=True, plots=True, save=True, save_period=-1, cache=False, amp=True,
        project=str(C.RUNS), name=args.tag, exist_ok=True, device=args.device,
        verbose=True, pretrained=False, **recipe.hyp,
    )
    train_kwargs.update(json.loads(args.extra))
    C.write_json(run_dir / "run_config.json", dict(
        tag=args.tag, variant=args.variant, recipe=recipe.name,
        recipe_dict={k: v for k, v in recipe.__dict__.items()},
        train_kwargs={k: v for k, v in train_kwargs.items() if k != "data"},
        init_weights=str(init), nc=nc, gpu=C.gpu_name(),
    ))

    # 3) train
    model = YOLO(str(init)) if Path(str(init)).exists() else YOLO(str(init))
    C.log(f"training {args.variant} / {recipe.name}: {args.epochs} epochs @ {args.imgsz}")
    model.train(trainer=FusionTrainer, **train_kwargs)

    # 4) final bookkeeping
    best = C.RUNS / args.tag / "weights" / "best.pt"
    info = dict(tag=args.tag, variant=args.variant, recipe=recipe.name,
                best=str(best), exists=best.exists())
    if best.exists():
        m, _ = None, None
        from ultralytics.nn.tasks import attempt_load_one_weight

        m, _ = attempt_load_one_weight(str(best))
        info.update(summary(m, args.imgsz))
        info["nc"] = getattr(m, "nc", nc)
    C.write_json(run_dir / "model_info.json", info)
    C.log(f"done -> {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
