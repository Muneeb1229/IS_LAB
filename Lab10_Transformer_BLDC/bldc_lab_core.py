"""
bldc_lab_core.py
================
Lab 10 | Transformer-Based Fault Diagnosis of a BLDC Motor — computational core.

Everything that is NOT the command-line driver lives here:
  * data loading + integrity checks (shape, NaN/inf, class balance, session-level split)
  * channel standardisation with TRAINING statistics only
  * the three architectures of the lab manual (flattened MLP, 2-layer LSTM,
    2-block / 4-head Transformer encoder with sinusoidal positional encoding)
  * the common training protocol (Adam 1e-3, wd 1e-4, batch 128, <=60 epochs,
    early stopping on validation loss with patience 10, grad-clip 1.0,
    restore the best-validation checkpoint) with wall-clock timing
  * test evaluation (accuracy, macro P/R/F1, per-class report, 3x3 confusion)
  * attention extraction and every figure required by Section 10.2 / 11 / 12

The data are a synthetic teaching benchmark, not measured motor data.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ──────────────────────────────────────────────────────────────────────────────
# [C1] Constants fixed by the lab manual
# ──────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = ["HEALTHY", "MECHANICAL_FAULT", "ELECTRICAL_FAULT"]
CLASS_SHORT = ["Healthy", "Mechanical", "Electrical"]
CHANNEL_NAMES = ["Front vibration env.", "Rear vibration env.", "Current deviation", "Speed deviation"]
SEQ_LEN, N_CH, N_CLASSES = 128, 4, 3
FS_HZ = 100.0
SPLITS = ["train", "val", "test"]
EXPECTED_N = {"train": 5040, "val": 1080, "test": 1080}
SEEDS = [17, 29, 41]

MODEL_KEYS = ["mlp", "lstm", "transformer"]
MODEL_LABELS = {"mlp": "Flattened MLP", "lstm": "LSTM", "transformer": "Transformer",
                "transformer_nope": "Transformer (no PE)"}


@dataclass
class TrainConfig:
    """Section 9 of the lab manual (defaults = lab specification)."""
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 60
    patience: int = 10
    min_delta: float = 1e-4
    grad_clip: float = 1.0


LAB_SPEC = TrainConfig()

# ──────────────────────────────────────────────────────────────────────────────
# [C2] Visual theme (same dark theme as the earlier lab reports)
# ──────────────────────────────────────────────────────────────────────────────
THEME = dict(bg="#0b1020", panel="#10172b", card="#141d36", grid="#22305a",
             text="#e7ecff", muted="#8b98c2", accent="#38bdf8", accent2="#a78bfa",
             good="#34d399", bad="#fb7185")
CLASS_COLORS = ["#34d399", "#fbbf24", "#f472b6"]
CHANNEL_COLORS = ["#38bdf8", "#a78bfa", "#fbbf24", "#34d399"]
MODEL_COLORS = {"mlp": "#fb7185", "lstm": "#38bdf8", "transformer": "#a78bfa",
                "transformer_nope": "#fbbf24"}


def apply_mpl_theme() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": THEME["card"], "axes.facecolor": THEME["card"],
        "savefig.facecolor": THEME["card"], "axes.edgecolor": THEME["grid"],
        "axes.labelcolor": THEME["muted"], "axes.titlecolor": THEME["text"],
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.labelsize": 9.5,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": THEME["grid"], "grid.alpha": 0.55,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": THEME["muted"], "ytick.color": THEME["muted"],
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "text.color": THEME["text"],
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": THEME["text"],
        "font.family": ["DejaVu Sans"], "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
    })


apply_mpl_theme()


def _save(fig, path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# [C3] Data loading, integrity checks, train-only normalisation
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class LabData:
    X_raw: np.ndarray                 # (7200, 128, 4) unscaled synthetic feature units
    X: np.ndarray                     # standardised with TRAIN statistics only
    y: np.ndarray
    session_id: np.ndarray            # metadata, never a model input
    rpm: np.ndarray                   # metadata, never a model input
    load: np.ndarray                  # metadata, never a model input
    idx: Dict[str, np.ndarray]
    mu: np.ndarray
    sigma: np.ndarray
    meta: dict
    checks: List[tuple] = field(default_factory=list)

    def class_count_table(self) -> np.ndarray:
        """rows = classes, cols = train/val/test."""
        return np.array([[int(np.sum(self.y[self.idx[s]] == c)) for s in SPLITS] for c in range(N_CLASSES)])

    def session_count_table(self) -> np.ndarray:
        return np.array([[len(np.unique(self.session_id[self.idx[s]][self.y[self.idx[s]] == c]))
                          for s in SPLITS] for c in range(N_CLASSES)])


def normalise(X: np.ndarray, train_idx: np.ndarray):
    mu = X[train_idx].mean(axis=(0, 1), keepdims=True)
    sigma = X[train_idx].std(axis=(0, 1), keepdims=True)
    sigma = np.where(sigma < 1e-8, 1.0, sigma)
    return ((X - mu) / sigma).astype(np.float32), mu, sigma


def build_lab_data(X, y, session_id, rpm, load, train_idx, val_idx, test_idx, meta,
                   expected: Optional[Dict[str, int]] = EXPECTED_N) -> LabData:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    idx = {"train": np.asarray(train_idx), "val": np.asarray(val_idx), "test": np.asarray(test_idx)}
    checks: List[tuple] = []
    checks.append((X.shape[1:] == (SEQ_LEN, N_CH), f"X shape {X.shape}: {X.shape[1]} time steps x {X.shape[2]} channels"))
    checks.append((bool(np.isfinite(X).all()), "No NaN / inf values in X"))
    for s in SPLITS:
        ok = expected is None or len(idx[s]) == expected[s]
        classes = np.unique(y[idx[s]])
        checks.append((ok and len(classes) == N_CLASSES,
                       f"{s:<5} split: {len(idx[s]):,} sequences, all {len(classes)} classes present"))
    sess = {s: set(session_id[idx[s]].tolist()) for s in SPLITS}
    disjoint = not (sess["train"] & sess["val"] or sess["train"] & sess["test"] or sess["val"] & sess["test"])
    checks.append((disjoint, f"Session IDs disjoint across splits ({len(sess['train'])}/{len(sess['val'])}/{len(sess['test'])} sessions)"))
    all_idx = np.concatenate([idx[s] for s in SPLITS])
    checks.append((len(np.unique(all_idx)) == len(all_idx) == len(X), "Every sequence used exactly once across the three splits"))
    split_of = np.empty(len(X), dtype=np.int64)
    for k, s in enumerate(SPLITS):
        split_of[idx[s]] = k
    whole = all(len(np.unique(split_of[session_id == sid])) == 1 for sid in np.unique(session_id))
    checks.append((whole, f"All windows of each of the {len(np.unique(session_id))} sessions stay in one split"))
    Xn, mu, sigma = normalise(X, idx["train"])
    checks.append((True, f"Channel mean/std computed from the {len(idx['train']):,} training sequences only"))
    return LabData(X_raw=X, X=Xn, y=y, session_id=np.asarray(session_id), rpm=np.asarray(rpm),
                   load=np.asarray(load), idx=idx, mu=mu, sigma=sigma, meta=meta, checks=checks)


def load_lab_data(path: str) -> LabData:
    d = np.load(path)
    meta = json.loads(str(d["metadata_json"])) if "metadata_json" in d.files else {}
    return build_lab_data(d["X"], d["y"], d["session_id"], d["rpm"], d["load"],
                          d["train_idx"], d["val_idx"], d["test_idx"], meta)


def rpm_holdout_split(data: LabData, test_lo: float = 2100.0, seed: int = 7):
    """Experiment C: every session with nominal RPM >= test_lo goes to TEST; the remaining
    sessions are split ~82/18 into train/validation per class (session level)."""
    rng = np.random.default_rng(seed)
    sid_rpm = {int(s): float(data.rpm[data.session_id == s][0]) for s in np.unique(data.session_id)}
    sid_lab = {int(s): int(data.y[data.session_id == s][0]) for s in np.unique(data.session_id)}
    tr, va, te = [], [], []
    for c in range(N_CLASSES):
        sids = np.array([s for s in sid_rpm if sid_lab[s] == c])
        hold = sids[[sid_rpm[s] >= test_lo for s in sids]]
        rest = sids[[sid_rpm[s] < test_lo for s in sids]]
        rng.shuffle(rest)
        n_val = int(round(0.18 * len(rest)))
        te += hold.tolist(); va += rest[:n_val].tolist(); tr += rest[n_val:].tolist()
    f = lambda ss: np.flatnonzero(np.isin(data.session_id, ss))
    return f(tr), f(va), f(te)


# ──────────────────────────────────────────────────────────────────────────────
# [C4] Models (Sections 6–8 of the manual)
# ──────────────────────────────────────────────────────────────────────────────
def _torch():
    import torch
    return torch


def set_seeds(seed: int) -> None:
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(kind: str):
    torch = _torch()
    from torch import nn

    class FlattenedMLP(nn.Module):
        """(B,128,4) -> flatten 512 -> 128 ReLU (drop .25) -> 64 ReLU (drop .15) -> 3 logits."""
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(SEQ_LEN * N_CH, 128), nn.ReLU(), nn.Dropout(0.25),
                nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.15),
                nn.Linear(64, N_CLASSES))

        def forward(self, x):
            return self.net(x)

    class LSTMClassifier(nn.Module):
        """2-layer LSTM (4 -> 64), dropout 0.10 between layers; final hidden state of layer 2 -> 3 logits."""
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=N_CH, hidden_size=64, num_layers=2,
                                batch_first=True, dropout=0.10)
            self.dropout = nn.Dropout(0.10)
            self.classifier = nn.Linear(64, N_CLASSES)

        def forward(self, x):
            _, (h_n, _) = self.lstm(x)          # h_n: (layers, B, 64); zero initial state per sequence
            return self.classifier(self.dropout(h_n[-1]))

    class SinusoidalPositionalEncoding(nn.Module):
        """Fixed P[t, 2i] = sin(t / 10000^(2i/d)), P[t, 2i+1] = cos(...)."""
        def __init__(self, d_model=64, max_len=SEQ_LEN, enabled=True):
            super().__init__()
            pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
            pe = torch.zeros(1, max_len, d_model)
            pe[0, :, 0::2] = torch.sin(pos * div)
            pe[0, :, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe)
            self.enabled = enabled

        def forward(self, x):
            return x + self.pe[:, :x.size(1)] if self.enabled else x

    class EncoderBlock(nn.Module):
        """Pre-norm encoder block: x + MHA(LN(x)); x + FFN(LN(x)). 4 heads, FFN 128, dropout 0.10."""
        def __init__(self, d_model=64, n_heads=4, ff_dim=128, dropout=0.10):
            super().__init__()
            self.norm1 = nn.LayerNorm(d_model)
            self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.drop1 = nn.Dropout(dropout)
            self.norm2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, ff_dim), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(ff_dim, d_model), nn.Dropout(dropout))

        def forward(self, x, return_attention=False):
            h = self.norm1(x)
            # Q = hW_Q, K = hW_K, V = hW_V; softmax(QK^T/sqrt(16))V per head. No causal mask.
            out, w = self.attn(h, h, h, need_weights=return_attention, average_attn_weights=False)
            x = x + self.drop1(out)
            x = x + self.ff(self.norm2(x))
            return x, w

    class TransformerClassifier(nn.Module):
        """Linear embedding 4 -> 64, + sinusoidal PE, 2 encoder blocks, mean-pool over 128 tokens -> 3 logits."""
        def __init__(self, use_pe=True):
            super().__init__()
            self.embedding = nn.Linear(N_CH, 64)
            self.position = SinusoidalPositionalEncoding(64, SEQ_LEN, enabled=use_pe)
            self.blocks = nn.ModuleList([EncoderBlock() for _ in range(2)])
            self.final_norm = nn.LayerNorm(64)
            self.classifier = nn.Linear(64, N_CLASSES)

        def forward(self, x, return_attention=False):
            z = self.position(self.embedding(x))
            maps = []
            for blk in self.blocks:
                z, w = blk(z, return_attention)
                if return_attention:
                    maps.append(w)
            logits = self.classifier(self.final_norm(z).mean(dim=1))
            return (logits, maps) if return_attention else logits

    if kind == "mlp":
        return FlattenedMLP()
    if kind == "lstm":
        return LSTMClassifier()
    if kind == "transformer":
        return TransformerClassifier(use_pe=True)
    if kind == "transformer_nope":
        return TransformerClassifier(use_pe=False)
    raise ValueError(kind)


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# ──────────────────────────────────────────────────────────────────────────────
# [C5] Training protocol (Section 9) and evaluation (Section 10)
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class RunResult:
    kind: str
    seed: int
    params: int
    history: Dict[str, List[float]]
    best_epoch: int
    best_val_loss: float
    epochs_run: int
    stop_reason: str
    train_time_s: float
    test_y: np.ndarray
    test_pred: np.ndarray
    test_prob: np.ndarray
    metrics: Dict[str, float]
    per_class: Dict[str, List[float]]
    cm: np.ndarray
    model: object = None

    def row(self) -> dict:
        return {"model": MODEL_LABELS.get(self.kind, self.kind), "seed": self.seed,
                "params": self.params, "best_epoch": self.best_epoch,
                "epochs_run": self.epochs_run, "stop_reason": self.stop_reason,
                "best_val_loss": round(self.best_val_loss, 5),
                "train_time_s": round(self.train_time_s, 2),
                **{k: round(v, 5) for k, v in self.metrics.items()}}


def _batches(X, y, idx, bs, shuffle, rng=None):
    order = np.array(idx)
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        yield X[b], y[b]


def evaluate_split(model, X, y, idx, bs=512):
    torch = _torch()
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in _batches(X, y, idx, bs, False):
            probs.append(torch.softmax(model(torch.from_numpy(xb)), dim=1).numpy())
    prob = np.concatenate(probs)
    return y[idx], prob.argmax(1), prob


def compute_metrics(y_true, y_pred) -> tuple:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    pc = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    metrics = {"accuracy": float(accuracy_score(y_true, y_pred)), "macro_precision": float(p),
               "macro_recall": float(r), "macro_f1": float(f)}
    per_class = {"precision": pc[0].tolist(), "recall": pc[1].tolist(), "f1": pc[2].tolist(),
                 "support": pc[3].tolist()}
    return metrics, per_class, confusion_matrix(y_true, y_pred, labels=[0, 1, 2])


def train_model(kind: str, data: LabData, seed: int, cfg: TrainConfig = LAB_SPEC,
                log: Optional[Callable[[str], None]] = print, keep_model: bool = False) -> RunResult:
    torch = _torch()
    from torch import nn
    set_seeds(seed)
    model = build_model(kind)
    n_params = count_params(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    X, y = data.X, data.y
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epoch_s": []}
    best_val, best_state, best_epoch, stale = float("inf"), None, 0, 0
    stop_reason = f"max epochs ({cfg.max_epochs}) reached"
    t0 = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        te = time.perf_counter()
        model.train()
        tot, n, correct = 0.0, 0, 0
        for xb, yb in _batches(X, y, data.idx["train"], cfg.batch_size, True, rng):
            xb, yb = torch.from_numpy(xb), torch.from_numpy(yb)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += float(loss.item()) * len(yb); n += len(yb)
            correct += int((logits.argmax(1) == yb).sum())
        tr_loss, tr_acc = tot / n, correct / n
        model.eval()
        vt, vn, vc = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in _batches(X, y, data.idx["val"], 512, False):
                xb, yb = torch.from_numpy(xb), torch.from_numpy(yb)
                logits = model(xb)
                vt += float(loss_fn(logits, yb)) * len(yb); vn += len(yb)
                vc += int((logits.argmax(1) == yb).sum())
        va_loss, va_acc = vt / vn, vc / vn
        hist["train_loss"].append(tr_loss); hist["val_loss"].append(va_loss)
        hist["train_acc"].append(tr_acc); hist["val_acc"].append(va_acc)
        hist["epoch_s"].append(time.perf_counter() - te)
        improved = va_loss < best_val - cfg.min_delta
        if improved:
            best_val, best_epoch, stale = va_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
        if log:
            log(f"  [{kind:<11}] seed {seed} epoch {epoch:2d}  train {tr_loss:.4f}/{tr_acc:.3f}  "
                f"val {va_loss:.4f}/{va_acc:.3f}  best@{best_epoch}{' *' if improved else ''}  "
                f"{hist['epoch_s'][-1]:.1f}s")
        if stale >= cfg.patience:
            stop_reason = f"early stop: no val-loss improvement for {cfg.patience} epochs"
            break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state)                       # restore best-validation checkpoint
    ty, tp, prob = evaluate_split(model, X, y, data.idx["test"])  # test used once, after selection
    metrics, per_class, cm = compute_metrics(ty, tp)
    if log:
        log(f"  -> {MODEL_LABELS[kind]} seed {seed}: {len(hist['val_loss'])} epochs, best {best_epoch}, "
            f"{train_time:.1f}s | TEST acc {metrics['accuracy']:.4f} macro-F1 {metrics['macro_f1']:.4f} ({stop_reason})")
    return RunResult(kind, seed, n_params, hist, best_epoch, best_val, len(hist["val_loss"]), stop_reason,
                     train_time, ty, tp, prob, metrics, per_class, cm, model if keep_model else None)


def summarise(results: List[RunResult]) -> Dict[str, Dict[str, tuple]]:
    out: Dict[str, Dict[str, tuple]] = {}
    for kind in dict.fromkeys(r.kind for r in results):
        rs = [r for r in results if r.kind == kind]
        d = {}
        for m in ["accuracy", "macro_precision", "macro_recall", "macro_f1"]:
            v = np.array([r.metrics[m] for r in rs])
            d[m] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
        for m, get in [("train_time_s", lambda r: r.train_time_s), ("best_epoch", lambda r: r.best_epoch),
                       ("epochs_run", lambda r: r.epochs_run)]:
            v = np.array([get(r) for r in rs], dtype=float)
            d[m] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0)
        d["params"] = (rs[0].params, 0.0)
        out[kind] = d
    return out


def get_attention(model, x: np.ndarray):
    """x: (128, 4) standardised -> (logits, [layer1 (4,128,128), layer2 (4,128,128)])."""
    torch = _torch()
    model.eval()
    with torch.no_grad():
        logits, maps = model(torch.from_numpy(x[None].astype(np.float32)), return_attention=True)
    return torch.softmax(logits, 1)[0].numpy(), [m[0].numpy() for m in maps]


# ──────────────────────────────────────────────────────────────────────────────
# [C6] Figures
# ──────────────────────────────────────────────────────────────────────────────
def plot_class_counts(data: LabData, path: str) -> None:
    t = data.class_count_table()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.26
    for c in range(N_CLASSES):
        xs = np.arange(3) + (c - 1) * w
        bars = ax.bar(xs, t[c], w, color=CLASS_COLORS[c], label=CLASS_NAMES[c])
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 25, f"{int(b.get_height()):,}",
                    ha="center", fontsize=8, color=THEME["text"])
    ax.set_xticks(range(3), ["Train (210 sess./class)", "Validation (45)", "Test (45)"])
    ax.set_ylabel("sequences"); ax.set_ylim(0, t.max() * 1.18)
    ax.set_title("Class counts per session-level split"); ax.legend(ncol=3, loc="upper right")
    _save(fig, path)


def plot_sensor_examples(data: LabData, path: str, per_class: int = 2, seed: int = 3) -> List[int]:
    rng = np.random.default_rng(seed)
    picks = []
    for c in range(N_CLASSES):
        cand = data.idx["train"][data.y[data.idx["train"]] == c]
        picks += [(c, int(i)) for i in rng.choice(cand, per_class, replace=False)]
    t = np.arange(SEQ_LEN) / FS_HZ
    fig, axes = plt.subplots(N_CLASSES * per_class, 1, figsize=(10, 2.0 * N_CLASSES * per_class), sharex=True)
    for ax, (c, i) in zip(axes, picks):
        for ch in range(N_CH):
            ax.plot(t, data.X_raw[i, :, ch] + 0 * ch, color=CHANNEL_COLORS[ch], lw=1.2, label=CHANNEL_NAMES[ch])
        ax.set_ylabel("feature\nunits", fontsize=8)
        ax.set_title(f"{CLASS_NAMES[c]}  ·  sequence #{i}  ·  session {int(data.session_id[i])}  "
                     f"(rpm {data.rpm[i]:.0f}, load {data.load[i]*100:.0f}% – metadata only)",
                     fontsize=9.5, color=CLASS_COLORS[c], loc="left")
    axes[-1].set_xlabel("time [s]  (100 Hz, 128 samples)")
    axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.55))
    fig.suptitle("Figure 1 – Four-channel sensor examples (raw, before standardisation)", y=1.0,
                 color=THEME["text"], fontweight="bold")
    fig.tight_layout()
    _save(fig, path)
    return [i for _, i in picks]


def plot_class_means(data: LabData, path: str) -> None:
    """Mean |standardised value| per time step and class: the classes do NOT differ in level."""
    fig, axes = plt.subplots(1, N_CH, figsize=(12, 3.0), sharey=True)
    t = np.arange(SEQ_LEN) / FS_HZ
    tr = data.idx["train"]
    for ch, ax in enumerate(axes):
        for c in range(N_CLASSES):
            sel = tr[data.y[tr] == c]
            ax.plot(t, np.abs(data.X[sel, :, ch]).mean(0), color=CLASS_COLORS[c], lw=1.3, label=CLASS_SHORT[c])
        ax.set_title(CHANNEL_NAMES[ch], fontsize=9.5); ax.set_xlabel("time [s]")
    axes[0].set_ylabel("mean |x| (train)"); axes[0].legend()
    fig.suptitle("Class-average signal magnitude per channel (training split) – classes overlap in level",
                 color=THEME["text"], fontweight="bold", fontsize=10.5)
    fig.tight_layout(); _save(fig, path)


def plot_learning_curves(results: List[RunResult], kind: str, path: str) -> None:
    rs = [r for r in results if r.kind == kind]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    shades = [1.0, 0.75, 0.5]
    for r, a in zip(rs, shades):
        ep = np.arange(1, r.epochs_run + 1)
        axes[0].plot(ep, r.history["train_loss"], color=THEME["accent"], alpha=a, lw=1.3, ls="--")
        axes[0].plot(ep, r.history["val_loss"], color=MODEL_COLORS[kind], alpha=a, lw=1.8)
        axes[0].axvline(r.best_epoch, color=MODEL_COLORS[kind], alpha=0.35 * a, lw=1, ls=":")
        axes[0].scatter([r.best_epoch], [r.best_val_loss], color=THEME["text"], s=18, zorder=5)
        axes[1].plot(ep, r.history["train_acc"], color=THEME["accent"], alpha=a, lw=1.3, ls="--")
        axes[1].plot(ep, r.history["val_acc"], color=MODEL_COLORS[kind], alpha=a, lw=1.8)
    axes[0].set_ylabel("cross-entropy loss"); axes[1].set_ylabel("accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
    leg = [Line2D([], [], color=THEME["accent"], ls="--", label="training"),
           Line2D([], [], color=MODEL_COLORS[kind], label="validation"),
           Line2D([], [], color=THEME["text"], marker="o", ls="", ms=4, label="best val. epoch (restored)")]
    axes[0].legend(handles=leg); axes[1].set_ylim(0.3, 1.01)
    seeds = ", ".join(f"{r.seed}: best {r.best_epoch}/{r.epochs_run}" for r in rs)
    fig.suptitle(f"{MODEL_LABELS[kind]} learning curves – seeds {seeds}", color=THEME["text"],
                 fontweight="bold", fontsize=10.5)
    fig.tight_layout(); _save(fig, path)


def plot_learning_overlay(results: List[RunResult], path: str, seed: int = 17) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    for kind in MODEL_KEYS:
        r = next(r for r in results if r.kind == kind and r.seed == seed)
        ep = np.arange(1, r.epochs_run + 1)
        ax.plot(ep, r.history["train_loss"], color=MODEL_COLORS[kind], ls="--", lw=1.2, alpha=0.8)
        ax.plot(ep, r.history["val_loss"], color=MODEL_COLORS[kind], lw=2, label=f"{MODEL_LABELS[kind]} (best {r.best_epoch})")
        ax.scatter([r.best_epoch], [r.best_val_loss], color=MODEL_COLORS[kind], edgecolor=THEME["text"], s=40, zorder=5)
    ax.set_xlabel("epoch"); ax.set_ylabel("cross-entropy loss"); ax.set_yscale("log")
    ax.set_title(f"Training (dashed) and validation (solid) loss – all models, seed {seed}")
    ax.legend(); _save(fig, path)


def _draw_cm(ax, cm, title, normalise=False):
    m = cm / cm.sum(1, keepdims=True) if normalise else cm
    ax.imshow(m, cmap="magma", vmin=0, vmax=m.max())
    ax.grid(False)
    ax.set_xticks(range(3), CLASS_SHORT, rotation=15); ax.set_yticks(range(3), CLASS_SHORT)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    for i in range(3):
        for j in range(3):
            v = m[i, j]
            txt = f"{v:.2f}" if normalise else str(int(v))
            ax.text(j, i, txt, ha="center", va="center", fontsize=10, fontweight="bold",
                    color="#0b1020" if v > 0.55 * m.max() else THEME["text"])


def plot_confusions(results: List[RunResult], path: str, seed: int = 17) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, kind in zip(axes, MODEL_KEYS):
        r = next(r for r in results if r.kind == kind and r.seed == seed)
        _draw_cm(ax, r.cm, f"{MODEL_LABELS[kind]} (seed {seed})\nacc {r.metrics['accuracy']:.3f}")
    fig.tight_layout(); _save(fig, path)


def plot_confusions_pooled(results: List[RunResult], path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, kind in zip(axes, MODEL_KEYS):
        cm = sum(r.cm for r in results if r.kind == kind)
        _draw_cm(ax, cm, f"{MODEL_LABELS[kind]} – row-normalised,\npooled over 3 seeds", normalise=True)
    fig.tight_layout(); _save(fig, path)


def plot_model_comparison(summary, path: str) -> None:
    metrics = [("accuracy", "Accuracy"), ("macro_precision", "Macro-P"), ("macro_recall", "Macro-R"), ("macro_f1", "Macro-F1")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [2.4, 1, 1]})
    ax = axes[0]; w = 0.26
    for k, kind in enumerate(MODEL_KEYS):
        xs = np.arange(len(metrics)) + (k - 1) * w
        means = [summary[kind][m][0] for m, _ in metrics]; sds = [summary[kind][m][1] for m, _ in metrics]
        ax.bar(xs, means, w, yerr=sds, capsize=3, color=MODEL_COLORS[kind], label=MODEL_LABELS[kind],
               error_kw=dict(ecolor=THEME["text"], lw=1))
        for x, m, sd in zip(xs, means, sds):
            ax.text(x, m + sd + 0.012, f"{m:.3f}", ha="center", fontsize=6.6, va="bottom")
    ax.set_xticks(range(len(metrics)), [l for _, l in metrics]); ax.set_ylim(0, 1.12)
    ax.axhline(1 / 3, color=THEME["muted"], ls=":", lw=1); ax.text(-0.45, 1 / 3 + 0.01, "chance", fontsize=7.5, color=THEME["muted"], ha="left")
    ax.set_title("Test metrics, mean ± sd over seeds 17/29/41"); ax.legend(loc="upper left", ncol=3, fontsize=8)
    for ax, (key, title, fmt) in zip(axes[1:], [("params", "Trainable parameters", "{:,.0f}"),
                                                 ("train_time_s", "Training time [s] (CPU)", "{:.1f}")]):
        means = [summary[k][key][0] for k in MODEL_KEYS]; sds = [summary[k][key][1] for k in MODEL_KEYS]
        bars = ax.bar(range(3), means, yerr=sds if key != "params" else None, capsize=3,
                      color=[MODEL_COLORS[k] for k in MODEL_KEYS], error_kw=dict(ecolor=THEME["text"], lw=1))
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m * 1.02, fmt.format(m), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(3), ["MLP", "LSTM", "Transf."]); ax.set_title(title)
        ax.set_ylim(0, max(m + (s if key != "params" else 0) for m, s in zip(means, sds)) * 1.15)
    fig.tight_layout(); _save(fig, path)


def plot_per_class_f1(summary_pc: Dict[str, np.ndarray], path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6)); w = 0.26
    for k, kind in enumerate(MODEL_KEYS):
        v = summary_pc[kind]  # (seeds, 3)
        xs = np.arange(3) + (k - 1) * w
        ax.bar(xs, v.mean(0), w, yerr=v.std(0, ddof=1), capsize=3, color=MODEL_COLORS[kind], label=MODEL_LABELS[kind],
               error_kw=dict(ecolor=THEME["text"], lw=1))
    ax.set_xticks(range(3), CLASS_NAMES); ax.set_ylim(0, 1.1); ax.set_ylabel("test F1")
    ax.set_title("Per-class test F1 (mean ± sd over 3 seeds)"); ax.legend(ncol=3, loc="upper center")
    _save(fig, path)


def event_positions(x_raw: np.ndarray) -> List[int]:
    """Approximate main-event time per channel = arg-max of |x - median| (for annotation only)."""
    return [int(np.argmax(np.abs(x_raw[:, ch] - np.median(x_raw[:, ch])))) for ch in range(N_CH)]


def plot_attention_maps(model, data: LabData, i: int, path: str, title: str) -> dict:
    prob, maps = get_attention(model, data.X[i])
    ev = event_positions(data.X_raw[i])
    fig = plt.figure(figsize=(14, 8.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.55, 1, 1], hspace=0.42, wspace=0.25)
    ax0 = fig.add_subplot(gs[0, :])
    for ch in range(N_CH):
        ax0.plot(data.X[i, :, ch], color=CHANNEL_COLORS[ch], lw=1.2, label=CHANNEL_NAMES[ch])
        ax0.axvline(ev[ch], color=CHANNEL_COLORS[ch], ls=":", lw=1)
    ax0.set_xlim(0, SEQ_LEN - 1); ax0.set_xlabel("time step"); ax0.legend(ncol=4, fontsize=7.5, loc="upper left")
    pred = int(prob.argmax())
    ax0.set_title(f"{title}: test seq #{i}  ·  true {CLASS_NAMES[data.y[i]]}  ·  predicted {CLASS_NAMES[pred]} "
                  f"(p = {prob[pred]:.2f})  ·  dotted = main event per channel", fontsize=9.5, loc="left",
                  color=THEME["good"] if pred == data.y[i] else THEME["bad"])
    for L in range(2):
        for h in range(4):
            ax = fig.add_subplot(gs[L + 1, h])
            ax.imshow(maps[L][h], origin="lower", cmap="viridis", aspect="auto")
            ax.grid(False)
            for ch, c in zip(range(N_CH), CHANNEL_COLORS):
                ax.axvline(ev[ch], color=c, lw=0.8, ls=":", alpha=0.9)
            ax.set_title(f"Layer {L+1} · head {h+1}", fontsize=9)
            ax.set_xlabel("key time step", fontsize=8)
            if h == 0:
                ax.set_ylabel("query time step", fontsize=8)
    _save(fig, path)
    return {"index": i, "true": int(data.y[i]), "pred": pred, "prob": prob.tolist(), "events": ev, "maps": maps}


def plot_attention_received(model, data: LabData, picks: List[int], path: str) -> None:
    """Attention each key position receives, averaged over queries and heads (layer 1 and 2)."""
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 2.4 * len(picks)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, i in zip(axes, picks):
        prob, maps = get_attention(model, data.X[i])
        ev = event_positions(data.X_raw[i])
        ax2 = ax.twinx()
        for ch in range(N_CH):
            ax2.plot(data.X[i, :, ch], color=CHANNEL_COLORS[ch], lw=0.8, alpha=0.45)
            ax.axvline(ev[ch], color=CHANNEL_COLORS[ch], ls=":", lw=1)
        ax2.set_yticks([]); ax2.grid(False)
        for L, ls in zip(range(2), ["-", "--"]):
            ax.plot(maps[L].mean(axis=(0, 1)), color=THEME["text"], ls=ls, lw=1.6, label=f"layer {L+1}")
        ax.set_ylabel("mean attn.\nreceived", fontsize=8)
        ax.set_title(f"true {CLASS_NAMES[data.y[i]]} · pred {CLASS_NAMES[int(prob.argmax())]}", fontsize=9, loc="left",
                     color=CLASS_COLORS[data.y[i]])
    axes[0].legend(loc="upper right"); axes[-1].set_xlabel("key time step")
    fig.suptitle("Attention received per key position (avg. over queries & heads) with signals in the background",
                 color=THEME["text"], fontweight="bold", fontsize=10.5)
    fig.tight_layout(); _save(fig, path)


def plot_experiment_bars(rows: List[dict], path: str, title: str, xlab_key: str = "label") -> None:
    """rows: [{'label', 'kind', 'acc_mean', 'acc_sd', 'f1_mean', 'f1_sd'}]"""
    labels = list(dict.fromkeys(r[xlab_key] for r in rows))
    kinds = list(dict.fromkeys(r["kind"] for r in rows))
    fig, ax = plt.subplots(figsize=(max(7, 2.4 * len(labels)), 3.9))
    w = 0.8 / len(kinds)
    for k, kind in enumerate(kinds):
        xs, ms, ss = [], [], []
        for j, lab in enumerate(labels):
            r = next((r for r in rows if r[xlab_key] == lab and r["kind"] == kind), None)
            if r is None:
                continue
            xs.append(j + (k - (len(kinds) - 1) / 2) * w); ms.append(r["acc_mean"]); ss.append(r["acc_sd"])
        ax.bar(xs, ms, w, yerr=ss, capsize=3, color=MODEL_COLORS[kind], label=MODEL_LABELS[kind],
               error_kw=dict(ecolor=THEME["text"], lw=1))
        for x, m in zip(xs, ms):
            ax.text(x, m + 0.015, f"{m:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(labels)), labels); ax.set_ylim(0, 1.12); ax.set_ylabel("test accuracy")
    ax.axhline(1 / 3, color=THEME["muted"], ls=":", lw=1)
    ax.set_title(title); ax.legend(ncol=len(kinds), loc="upper center", fontsize=8)
    _save(fig, path)
