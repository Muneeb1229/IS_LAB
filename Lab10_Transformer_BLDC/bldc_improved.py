"""
bldc_improved.py
================
Lab 10 extension: pushing the LSTM and the Transformer towards 100 % test accuracy.

Only legitimate changes are used: the input data, the session-level split, train-only
normalisation and checkpoint selection on VALIDATION loss stay exactly as in the main lab.
The test split is evaluated once per run, after the checkpoint has been chosen.

What changes compared with the lab-spec models (bldc_lab_core.py):
  1. Label-preserving data augmentation (training split only), derived from how the
     generator builds the classes:
       * swap front <-> rear vibration channel     (mechanical fault uses either one at random,
                                                    the other classes treat both alike)
       * random sign of the current and speed channels (the generator draws these signs at random)
       * small random time shift (+-6 samples, edge padding): every lag is unchanged
       * per-channel gain 0.9-1.1 and small additive noise
  2. Architecture:
       * a 1-D convolutional stem in front of both sequence models, so that each token / LSTM
         input already describes the local shape of an event (onset, peak, tail)
       * Transformer+: conv stem (stride 2) -> 64 tokens, d_model 64, sinusoidal PE, 3 pre-norm blocks,
         4 heads, FFN 128, mean+max pooling
       * LSTM+: conv stem -> 2-layer BIDIRECTIONAL LSTM (hidden 64), mean+max pooling over time
  3. Optimisation: AdamW (wd 1e-2), one-cycle learning-rate schedule, label smoothing 0.05 on
     the training loss, up to 80 epochs, early stopping on validation loss with patience 25.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

import bldc_lab_core as core

MODEL_LABELS_PLUS = {"lstm_plus": "LSTM+ (conv + BiLSTM)", "transformer_plus": "Transformer+ (conv stem)",
                     "lstm_aug": "LSTM (lab spec) + new training", "transformer_aug": "Transformer (lab spec) + new training"}
core.MODEL_LABELS.update(MODEL_LABELS_PLUS)
core.MODEL_COLORS.update({"lstm_plus": "#22d3ee", "transformer_plus": "#e879f9",
                          "lstm_aug": "#7dd3fc", "transformer_aug": "#c4b5fd"})


@dataclass
class PlusConfig:
    lr: float = 2e-3
    weight_decay: float = 1e-2
    batch_size: int = 128
    max_epochs: int = 80
    patience: int = 25
    min_delta: float = 1e-4
    grad_clip: float = 1.0
    label_smoothing: float = 0.05
    augment: bool = True
    max_shift: int = 6


# ──────────────────────────────────────────────────────────────────────────────
# augmentation (on RAW feature units, then train-only normalisation)
# ──────────────────────────────────────────────────────────────────────────────
def augment_batch(xr: np.ndarray, rng: np.random.Generator, max_shift: int = 6) -> np.ndarray:
    """xr: (B, 128, 4) raw units. Every transform keeps all event lags -> label preserved."""
    x = xr.copy()
    B = len(x)
    sw = rng.random(B) < 0.5                                   # front <-> rear vibration
    x[sw, :, 0], x[sw, :, 1] = xr[sw, :, 1], xr[sw, :, 0]
    for ch in (2, 3):                                          # random event sign (as in the generator)
        flip = rng.random(B) < 0.5
        x[flip, :, ch] *= -1.0
    if max_shift:
        shifts = rng.integers(-max_shift, max_shift + 1, size=B)
        for b in np.flatnonzero(shifts):
            s = int(shifts[b])
            if s > 0:
                x[b] = np.concatenate([np.repeat(x[b, :1], s, 0), x[b, :-s]], 0)
            else:
                x[b] = np.concatenate([x[b, -s:], np.repeat(x[b, -1:], -s, 0)], 0)
    x *= rng.uniform(0.9, 1.1, size=(B, 1, 4)).astype(np.float32)
    x += rng.normal(0, 0.03, size=x.shape).astype(np.float32)
    return x


# ──────────────────────────────────────────────────────────────────────────────
# models
# ──────────────────────────────────────────────────────────────────────────────
def build_plus_model(kind: str):
    import torch
    from torch import nn

    class ConvStem(nn.Module):
        """Conv(4->32, k7) -> Conv(32->64, k5, stride 2): 128 steps -> 64 tokens of 2 samples each.
        Each token sees an 11-sample neighbourhood, so sub-token event timing stays in the features."""
        def __init__(self, c_out=64):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(4, 32, 7, padding=3), nn.BatchNorm1d(32), nn.GELU(),
                nn.Conv1d(32, c_out, 5, padding=2, stride=2), nn.BatchNorm1d(c_out), nn.GELU())

        def forward(self, x):                      # (B, T, 4) -> (B, T, c_out)
            return self.net(x.transpose(1, 2)).transpose(1, 2)

    class TransformerPlus(nn.Module):
        def __init__(self, d=64, layers=3):
            super().__init__()
            self.stem = ConvStem(d)
            ref = core.build_model("transformer")              # reuse PE and encoder-block code
            self.position = ref.position
            Block = type(ref.blocks[0])
            self.blocks = nn.ModuleList([Block() for _ in range(layers)])
            self.final_norm = nn.LayerNorm(d)
            self.head = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 3))

        def forward(self, x, return_attention=False):
            z = self.position(self.stem(x))
            maps = []
            for blk in self.blocks:
                z, w = blk(z, return_attention)
                if return_attention:
                    maps.append(w)
            z = self.final_norm(z)
            logits = self.head(torch.cat([z.mean(1), z.amax(1)], -1))
            return (logits, maps) if return_attention else logits

    class LSTMPlus(nn.Module):
        def __init__(self, h=64):
            super().__init__()
            self.stem = ConvStem(64)
            self.lstm = nn.LSTM(64, h, num_layers=2, batch_first=True, dropout=0.1, bidirectional=True)
            self.head = nn.Sequential(nn.Linear(4 * h, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 3))

        def forward(self, x):
            out, _ = self.lstm(self.stem(x))                   # (B, T, 2h)
            return self.head(torch.cat([out.mean(1), out.amax(1)], -1))

    if kind == "transformer_plus":
        return TransformerPlus()
    if kind == "lstm_plus":
        return LSTMPlus()
    if kind == "transformer_aug":
        return core.build_model("transformer")
    if kind == "lstm_aug":
        return core.build_model("lstm")
    raise ValueError(kind)


# ──────────────────────────────────────────────────────────────────────────────
# training (same selection rule as the lab: lowest validation cross-entropy)
# ──────────────────────────────────────────────────────────────────────────────
def train_plus(kind: str, data: core.LabData, seed: int, cfg: PlusConfig = PlusConfig(),
               log: Optional[Callable[[str], None]] = print, keep_model: bool = True) -> core.RunResult:
    import torch
    from torch import nn
    core.set_seeds(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # Colab GPU if present
    model = build_plus_model(kind).to(dev)
    n_params = core.count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.max_epochs * math.ceil(len(data.idx["train"]) / cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.15)
    train_loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    eval_loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    mu, sd = data.mu.astype(np.float32), data.sigma.astype(np.float32)
    Xr, X, y = data.X_raw, data.X, data.y
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epoch_s": []}
    best_val, best_state, best_epoch, stale = float("inf"), None, 0, 0
    stop_reason = f"max epochs ({cfg.max_epochs}) reached"
    t0 = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        te = time.perf_counter()
        model.train()
        order = np.array(data.idx["train"]); rng.shuffle(order)
        tot = n = correct = 0
        for i in range(0, len(order), cfg.batch_size):
            b = order[i:i + cfg.batch_size]
            xb = augment_batch(Xr[b], rng, cfg.max_shift) if cfg.augment else Xr[b]
            xb = torch.from_numpy(((xb - mu) / sd).astype(np.float32)).to(dev)
            yb = torch.from_numpy(y[b]).to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = train_loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step(); sched.step()
            tot += float(loss.detach()) * len(b); n += len(b); correct += int((logits.argmax(1) == yb).sum())
        model.eval()
        with torch.no_grad():
            vx = torch.from_numpy(X[data.idx["val"]]).to(dev); vy = torch.from_numpy(y[data.idx["val"]]).to(dev)
            vl = model(vx)
            va_loss = float(eval_loss_fn(vl, vy)); va_acc = float((vl.argmax(1) == vy).float().mean())
        hist["train_loss"].append(tot / n); hist["train_acc"].append(correct / n)
        hist["val_loss"].append(va_loss); hist["val_acc"].append(va_acc)
        hist["epoch_s"].append(time.perf_counter() - te)
        improved = va_loss < best_val - cfg.min_delta
        if improved:
            best_val, best_epoch, stale = va_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if log:
            log(f"  [{kind:<16}] seed {seed} epoch {epoch:3d}  train {tot/n:.4f}/{correct/n:.3f}  "
                f"val {va_loss:.4f}/{va_acc:.3f}  best@{best_epoch}{' *' if improved else ''}  "
                f"lr {sched.get_last_lr()[0]:.2e}  {hist['epoch_s'][-1]:.1f}s")
        if stale >= cfg.patience:
            stop_reason = f"early stop: no val-loss improvement for {cfg.patience} epochs"
            break
    train_time = time.perf_counter() - t0
    model = model.cpu()
    model.load_state_dict(best_state)
    ty, tp, prob = core.evaluate_split(model, X, y, data.idx["test"])
    metrics, per_class, cm = core.compute_metrics(ty, tp)
    if log:
        log(f"  -> {core.MODEL_LABELS[kind]} seed {seed}: {len(hist['val_loss'])} epochs, best {best_epoch}, "
            f"{train_time:.1f}s | TEST acc {metrics['accuracy']:.4f} macro-F1 {metrics['macro_f1']:.4f} ({stop_reason})")
    return core.RunResult(kind, seed, n_params, hist, best_epoch, best_val, len(hist["val_loss"]), stop_reason,
                          train_time, ty, tp, prob, metrics, per_class, cm, model if keep_model else None)
