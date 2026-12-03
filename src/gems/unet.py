"""V3 model: a U-Net that learns its own spatial filters from the feature bands.

It implements the same `fit` / `predict` pair as the gradient-boosted trees in `gems.model`, so
the runner's spatial folds, withheld-fault scoring, post-processing and submission are unchanged.

- **Inputs.** Every feature in the stack, quantile-normalized to [-1, 1] over the study area
  (the bands span many orders of magnitude), NaN set to 0, plus a validity channel (1 where
  the pixel is in the study area and has data). The normalization uses no labels, so it is
  computed once per feature stack and shared by every fit of a run.
- **Training.** Random square patches; a set fraction of them is centred on a known-fault
  pixel of the training mask, the rest on any training pixel. The loss counts only pixels in
  the training mask (`train`), so held-out regions and withheld faults never contribute as
  positives. A run sets `[sampling] negative_ratio` very high so `train` is every eligible
  pixel. Targets are the known faults, optionally softened with the DTI's triangular kernel
  over `target_tolerance` metres. The loss is BCE (with a positive-class weight) plus the
  Tversky loss with the metric's alpha = 0.2 and beta = 0.8.
- **Prediction.** The whole grid in overlapping tiles; each tile keeps only its centre.
"""

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch import nn

from gems.dti import ALPHA, BETA, PIXEL_SIZE_M
from gems.features import FeatureStack

UNET_DEFAULTS: dict[str, Any] = {
    "base_channels": 32,  # channels of the first level; doubled at each level down
    "depth": 4,  # number of 2x down-samplings
    "patch_size": 256,  # pixels; a multiple of 2**depth
    "batch_size": 16,
    "steps": 3000,  # optimizer steps per fit
    "learning_rate": 1e-3,  # peak of a one-cycle schedule
    "weight_decay": 1e-4,
    "fault_patch_fraction": 0.5,  # share of patches centred on a known-fault pixel
    "target_tolerance": 0.0,  # metres; > 0 softens targets with the DTI's triangular kernel
    "pos_weight": 10.0,  # BCE weight of the fault class
    "bce_weight": 1.0,
    "tversky_weight": 1.0,
    "augment": "flips",  # "none", "flips" or "dihedral" (flips plus 90-degree rotations)
    "tta": True,  # average predictions over horizontal and vertical flips
    "predict_tile": 1024,  # pixels per prediction tile, before the margin
    "predict_margin": 64,  # context pixels on each side of a tile, discarded after predicting
    "quantiles": 1000,  # resolution of the quantile normalization
    "seed": 0,
    "device": "auto",  # "auto" (CUDA if available), "cuda" or "cpu"
    "amp": True,  # bfloat16 autocast on CUDA
    "log_every": 500,  # steps between loss messages; 0 for none
}


class UNetModel:
    def __init__(self, **params: Any):
        unknown = set(params) - set(UNET_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown U-Net [model] settings: {sorted(unknown)}")
        self.params = {**UNET_DEFAULTS, **params}
        p = self.params
        if p["augment"] not in ("none", "flips", "dihedral"):
            raise ValueError(f"augment must be 'none', 'flips' or 'dihedral', not {p['augment']!r}")
        if p["patch_size"] % 2 ** p["depth"]:
            raise ValueError(f"patch_size {p['patch_size']} is not a multiple of 2**depth = {2 ** p['depth']}")
        if p["device"] == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(p["device"])
        self._net: UNet | None = None

    def fit(self, features: FeatureStack, known_faults: np.ndarray, train: np.ndarray) -> UNetModel:
        """Train on the pixels in `train`, with known faults as the positive class."""
        p = self.params
        torch.manual_seed(p["seed"])
        torch.backends.cudnn.benchmark = True  # fixed patch size: let cuDNN pick the fastest kernels
        rng = np.random.default_rng(p["seed"])
        inputs = _grid_inputs(features, p["quantiles"], self.device)
        h, w = features.domain.shape
        patch = p["patch_size"]
        inputs = _pad_to(inputs, max(h, patch), max(w, patch))
        target = torch.from_numpy(_targets(known_faults & train, p["target_tolerance"])).to(self.device)
        mask = torch.from_numpy(train.astype(np.float32)).to(self.device)
        target, mask = (_pad_to(t[None], *inputs.shape[1:])[0] for t in (target, mask))

        positives, anywhere = np.flatnonzero(known_faults & train), np.flatnonzero(train)
        if len(anywhere) == 0:
            raise ValueError("No training pixels")
        net = UNet(inputs.shape[0], p["base_channels"], p["depth"]).to(self.device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"])
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=p["learning_rate"], total_steps=p["steps"])
        pos_weight = torch.tensor(p["pos_weight"], device=self.device)
        amp = p["amp"] and self.device.type == "cuda"

        net.train()
        running = 0.0
        for step in range(1, p["steps"] + 1):
            on_fault = rng.random(p["batch_size"]) < p["fault_patch_fraction"]
            centres = np.where(
                on_fault & (len(positives) > 0),
                rng.choice(positives if len(positives) else anywhere, p["batch_size"]),
                rng.choice(anywhere, p["batch_size"]),
            )
            tops = _patch_starts(centres // w, patch, inputs.shape[1], rng)
            lefts = _patch_starts(centres % w, patch, inputs.shape[2], rng)
            x = torch.stack([inputs[:, t : t + patch, l : l + patch] for t, l in zip(tops, lefts)])
            y = torch.stack([target[t : t + patch, l : l + patch] for t, l in zip(tops, lefts)])[:, None]
            m = torch.stack([mask[t : t + patch, l : l + patch] for t, l in zip(tops, lefts)])[:, None]
            x, y, m = _augment(x, y, m, p["augment"], rng)

            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                logits = net(x.float())
            loss = _loss(logits.float(), y, m, pos_weight, p["bce_weight"], p["tversky_weight"])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            running += loss.item()
            if p["log_every"] and step % p["log_every"] == 0:
                print(f"[gems]   U-Net step {step}/{p['steps']}: loss {running / p['log_every']:.4f}", flush=True)
                running = 0.0
        self._net = net
        return self

    @torch.no_grad()
    def predict(self, features: FeatureStack, where: np.ndarray) -> np.ndarray:
        """Fault probability for the pixels in `where`, as a float32 grid that is NaN elsewhere."""
        if self._net is None:
            raise RuntimeError("fit() the model before predict()")
        p = self.params
        net = self._net.eval()
        inputs = _grid_inputs(features, p["quantiles"], self.device)
        h, w = where.shape
        unit = 2 ** p["depth"]
        tile = min(p["predict_tile"], _round_up(max(h, w), unit))
        tile = _round_up(tile, unit)
        margin = _round_up(p["predict_margin"], unit)
        n_r, n_c = -(-h // tile), -(-w // tile)
        padded = F.pad(inputs, (margin, n_c * tile - w + margin, margin, n_r * tile - h + margin))
        amp = p["amp"] and self.device.type == "cuda"
        prob = torch.empty((n_r * tile, n_c * tile), dtype=torch.float32, device=self.device)
        flips = [(), (-1,), (-2,), (-2, -1)] if p["tta"] else [()]
        for i in range(n_r):
            for j in range(n_c):
                x = padded[None, :, i * tile : (i + 1) * tile + 2 * margin, j * tile : (j + 1) * tile + 2 * margin]
                total = torch.zeros(x.shape[-2:], device=self.device)
                for dims in flips:
                    xf = torch.flip(x, dims) if dims else x
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                        out = torch.sigmoid(net(xf.float()).float())[0, 0]
                    total += torch.flip(out, dims) if dims else out
                core = total[margin : margin + tile, margin : margin + tile] / len(flips)
                prob[i * tile : (i + 1) * tile, j * tile : (j + 1) * tile] = core
        result = prob[:h, :w].cpu().numpy()
        out = np.full(where.shape, np.nan, dtype=np.float32)
        out[where] = result[where]
        return out


# --- Network ---


class UNet(nn.Module):
    """A plain U-Net: two 3x3 conv-BN-ReLU per level, max-pool down, bilinear up, skip concat."""

    def __init__(self, in_channels: int, base_channels: int, depth: int):
        super().__init__()
        widths = [base_channels * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList()
        prev = in_channels
        for width in widths:
            self.down.append(_block(prev, width))
            prev = width
        self.up = nn.ModuleList(_block(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for block in self.up:
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return self.head(x)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


# --- Inputs, targets, loss ---

# One feature stack's normalized grid, reused by every fit of a run. Holding the stack's values
# keeps their id from being reused while the entry exists.
_INPUT_CACHE: dict[str, Any] = {}


def _grid_inputs(features: FeatureStack, n_quantiles: int, device: torch.device) -> torch.Tensor:
    """(n_features + 1, rows, cols) float16 on `device`: normalized features and the validity channel."""
    key = (id(features.values), id(features.domain), n_quantiles, str(device))
    if _INPUT_CACHE.get("key") == key:
        return _INPUT_CACHE["inputs"]
    _INPUT_CACHE.clear()
    normalized = quantile_normalize(features.values, n_quantiles)
    valid = np.isfinite(features.values).any(axis=0)
    grid = np.zeros((features.n_features + 1, *features.domain.shape), dtype=np.float16)
    for i in range(features.n_features):
        grid[i][features.domain] = np.nan_to_num(normalized[i], nan=0.0)
    grid[-1][features.domain] = valid
    inputs = torch.from_numpy(grid).to(device)
    _INPUT_CACHE.update(key=key, inputs=inputs, values=features.values, domain=features.domain)
    return inputs


def quantile_normalize(values: np.ndarray, n_quantiles: int, sample: int = 500_000, seed: int = 0) -> np.ndarray:
    """Each row mapped through its own empirical CDF to [-1, 1]; NaN stays NaN.

    The quantiles come from a seeded sample of each row's finite values.
    """
    rng = np.random.default_rng(seed)
    out = np.full(values.shape, np.nan, dtype=np.float32)
    levels = np.linspace(0, 1, n_quantiles + 1)
    for i, row in enumerate(values):
        finite = np.isfinite(row)
        if not finite.any():
            continue
        vals = row[finite]
        if len(vals) > sample:
            vals = rng.choice(vals, sample, replace=False)
        # Tied quantiles (e.g. a band that is 0 over large areas) map to the mean of their levels.
        q, inverse = np.unique(np.quantile(vals, levels), return_inverse=True)
        mid = np.bincount(inverse, weights=levels) / np.bincount(inverse)
        out[i, finite] = 2 * np.interp(row[finite], q, mid) - 1 if len(q) > 1 else 0.0
    return out


def _targets(faults: np.ndarray, tolerance_m: float, pixel_size: float = PIXEL_SIZE_M) -> np.ndarray:
    """1 on fault pixels; with a tolerance, max(1 - d / tolerance, 0) of the distance d to the nearest."""
    if tolerance_m <= 0 or not faults.any():
        return faults.astype(np.float32)
    distance = ndimage.distance_transform_edt(~faults) * pixel_size
    return np.clip(1 - distance / tolerance_m, 0, 1).astype(np.float32)


def _loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor,
    bce_weight: float,
    tversky_weight: float,
) -> torch.Tensor:
    """Masked BCE plus the batch Tversky loss (alpha = 0.2 on false positives, beta = 0.8 on misses)."""
    n = mask.sum().clamp(min=1.0)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
    loss = bce_weight * (bce * mask).sum() / n
    if tversky_weight:
        prob = torch.sigmoid(logits) * mask
        tp = (prob * target).sum()
        fp = (prob * (1 - target)).sum()
        fn = ((1 - prob) * target * mask).sum()
        loss = loss + tversky_weight * (1 - tp / (tp + ALPHA * fp + BETA * fn + 1.0))
    return loss


# --- Patches and augmentation ---


def _patch_starts(centres: np.ndarray, patch: int, size: int, rng: np.random.Generator) -> np.ndarray:
    """Patch start positions with the centre pixel at a random place inside the patch."""
    offset = rng.integers(patch // 4, patch - patch // 4, size=len(centres))
    return np.clip(centres - offset, 0, size - patch)


def _augment(
    x: torch.Tensor, y: torch.Tensor, m: torch.Tensor, mode: str, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if mode == "none":
        return x, y, m
    out = ([], [], [])
    for b in range(x.shape[0]):
        dims = [d for d, flip in zip((-1, -2), rng.random(2) < 0.5) if flip]
        k = int(rng.integers(4)) if mode == "dihedral" else 0
        for t, acc in zip((x[b], y[b], m[b]), out):
            t = torch.flip(t, dims) if dims else t
            acc.append(torch.rot90(t, k, (-2, -1)) if k else t)
    return tuple(torch.stack(acc) for acc in out)  # type: ignore[return-value]


def _pad_to(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Zero-pad a (C, H, W) tensor at the bottom and right to at least rows x cols."""
    return F.pad(t, (0, max(0, cols - t.shape[-1]), 0, max(0, rows - t.shape[-2])))


def _round_up(n: int, unit: int) -> int:
    return -(-n // unit) * unit
