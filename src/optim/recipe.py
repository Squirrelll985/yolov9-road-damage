"""Training recipe components of the paper (Sec. III-D) that ultralytics does not ship.

* ``AGC``        — Adaptive Gradient Clipping (NFNets, Brock et al. 2021).  Table IV calls
                   the proposed optimizer "AGC + Lookahead".
* ``Lookahead``  — k-step slow/fast weight interpolation (Zhang et al. 2019).
* ``DynamicLR``  — cosine annealing (Table IV) multiplied by an *adaptive* factor that is
                   halved whenever validation fitness has not improved for `patience`
                   epochs.  Eq. (2) of the paper describes the same idea as a power-law
                   decay; both are available (`poly` / `cosine_dynamic`).
* ``RECIPES``    — the exact hyper-parameter sets used by the experiments:
                   `standard` (paper's baseline row of Table IV) and `advanced`
                   (mixup + mosaic + rotation/scale/colour jitter + selective masking).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


# --------------------------------------------------------------------------------------
# AGC + Lookahead
# --------------------------------------------------------------------------------------
class AGC:
    """Adaptive Gradient Clipping, unit-wise (NFNets, Brock et al. 2021).

    For every parameter tensor (a "unit") the gradient is clipped so that
    ``||g|| <= max(lambda * ||W||, eps)`` with lambda=0.01.  Unit-wise clipping is what the
    paper's "AGC" refers to; a global norm would be far too aggressive and stalls training.
    """

    def __init__(self, clipping: float = 0.01, eps: float = 1e-3):
        self.clipping = clipping
        self.eps = eps

    @torch.no_grad()
    def __call__(self, model: torch.nn.Module) -> float:
        clipped = 0
        total = 0
        for p in model.parameters():
            if p.grad is None:
                continue
            total += 1
            g = p.grad.detach()
            if not torch.isfinite(g).all():
                g.zero_()
                continue
            g_norm = torch.linalg.vector_norm(g)
            w_norm = torch.linalg.vector_norm(p.detach())
            max_norm = max(self.clipping * float(w_norm), self.eps)
            if float(g_norm) > max_norm:
                p.grad.mul_(max_norm / (float(g_norm) + 1e-6))
                clipped += 1
        return clipped / max(total, 1)


class Lookahead:
    """Lookahead optimizer wrapper (slow weights every `k` steps, blend factor `alpha`)."""

    def __init__(self, model: torch.nn.Module, k: int = 5, alpha: float = 0.5):
        self.k = k
        self.alpha = alpha
        self.slow = [p.detach().clone() for p in model.parameters()]
        self._step = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> bool:
        self._step += 1
        if self._step % self.k != 0:
            return False
        for slow, p in zip(self.slow, model.parameters()):
            slow.mul_(1.0 - self.alpha).add_(p.detach(), alpha=self.alpha)
            p.data.copy_(slow)
        return True

    def state_dict(self):
        return dict(k=self.k, alpha=self.alpha, step=self._step)


# --------------------------------------------------------------------------------------
# dynamic learning-rate schedule
# --------------------------------------------------------------------------------------
class DynamicLR:
    """Cosine (or power-law) base schedule with an adaptive plateau factor.

    The trainer calls ``factor(epoch)`` to obtain the multiplicative LR factor and
    ``notify(fitness)`` after every validation, which may halve the plateau factor.
    """

    def __init__(self, epochs: int, lrf: float = 0.01, warmup_epochs: float = 3.0,
                 mode: str = "cosine_dynamic", patience: int = 15, decay: float = 0.5,
                 min_factor: float = 0.02, power: float = 0.9):
        self.epochs = max(int(epochs), 1)
        self.lrf = lrf
        self.mode = mode
        self.patience = patience
        self.decay = decay
        self.min_factor = min_factor
        self.power = power
        self.dyn = 1.0
        self.best = -math.inf
        self.bad_epochs = 0
        self.history = []

    def base(self, epoch: int) -> float:
        x = max(0.0, min(1.0, epoch / max(self.epochs - 1, 1)))
        if self.mode == "poly":
            # Eq. (2): eta(t) = eta0 * (1 + gamma * t / T) ** (-decay_rate)
            gamma, decay_rate = 1.0, self.power
            return (1.0 + gamma * x) ** (-decay_rate)
        return self.lrf + (1.0 - self.lrf) * 0.5 * (1.0 + math.cos(math.pi * x))

    def factor(self, epoch: int) -> float:
        f = max(self.min_factor, self.base(epoch) * self.dyn)
        return f

    def notify(self, fitness: float) -> float:
        """Called once per validation; returns the current dynamic factor."""
        if fitness > self.best + 1e-5:
            self.best = fitness
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.dyn = max(self.min_factor, self.dyn * self.decay)
                self.bad_epochs = 0
        self.history.append((fitness, self.dyn))
        return self.dyn


# --------------------------------------------------------------------------------------
# recipes
# --------------------------------------------------------------------------------------
@dataclass
class Recipe:
    name: str
    optimizer: str = "SGD"            # SGD | AdamW
    lr0: float = 0.01
    lrf: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 0.0005
    cos_lr: bool = False
    dynamic_opt: bool = False         # AGC + Lookahead
    lr_mode: str = "linear"           # linear | cosine_dynamic | poly
    augmentation: str = "standard"    # standard | advanced
    selective_mask: float = 0.0       # Eq. (3) masking probability
    hyp: dict = field(default_factory=dict)


STANDARD_HYP = dict(
    mosaic=0.5, mixup=0.0, copy_paste=0.0,
    degrees=0.0, translate=0.1, scale=0.5, shear=0.0, perspective=0.0,
    fliplr=0.5, flipud=0.0,
    hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    erasing=0.4, close_mosaic=10,
)

ADVANCED_HYP = dict(
    mosaic=1.0, mixup=0.15, copy_paste=0.1,
    degrees=10.0, translate=0.1, scale=0.6, shear=2.0, perspective=0.0005,
    fliplr=0.5, flipud=0.1,
    hsv_h=0.02, hsv_s=0.75, hsv_v=0.5,
    erasing=0.4, close_mosaic=10,
)

RECIPES = {
    # paper Table IV, "Baseline YOLOv9s": SGD, static schedule, standard augmentation
    "standard": Recipe(
        name="standard", optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937,
        weight_decay=0.0005, cos_lr=False, dynamic_opt=False, lr_mode="linear",
        augmentation="standard", selective_mask=0.0, hyp=STANDARD_HYP,
    ),
    # + dynamic optimizer / adaptive cosine (paper Table IV, "Optimizer: AGC + Lookahead")
    "dynamic": Recipe(
        name="dynamic", optimizer="AdamW", lr0=0.0008, lrf=0.01, momentum=0.9,
        weight_decay=0.0005, cos_lr=True, dynamic_opt=True, lr_mode="cosine_dynamic",
        augmentation="standard", selective_mask=0.0, hyp=STANDARD_HYP,
    ),
    # + advanced augmentation & selective masking
    "advanced": Recipe(
        name="advanced", optimizer="AdamW", lr0=0.0008, lrf=0.01, momentum=0.9,
        weight_decay=0.0005, cos_lr=True, dynamic_opt=True, lr_mode="cosine_dynamic",
        augmentation="advanced", selective_mask=0.25, hyp=ADVANCED_HYP,
    ),
}
