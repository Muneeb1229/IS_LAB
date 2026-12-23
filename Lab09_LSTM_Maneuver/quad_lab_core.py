"""
quad_lab_core.py
================
Option-1 | Quadcopter Temporal Maneuver Recognition — computational core.

Everything that is NOT GUI lives here:
  * data loading + validation (fixed flight-level split, no re-splitting)
  * train-only feature standardisation
  * the three models (current-state MLP, flattened-sequence MLP, LSTM) with
    user-editable neurons per hidden layer (defaults = lab spec)
  * the training protocol (Adam 1e-3, batch 64, <=30 epochs, early stop p=4,
    restore best-validation-loss weights) with per-epoch wall-clock timing
  * a minimum-network search (smallest network reaching a validation target)
  * test evaluation (accuracy, macro P/R/F1, per-class report, 5x5 confusion)
  * every required figure, drawn onto a matplotlib Figure that is passed in
    (so the same code serves the GUI canvases, PNG export and the CLI)

PyTorch is imported lazily, so the data / plotting parts work without it.
"""
from __future__ import annotations

import copy
import os
import random
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.preprocessing import StandardScaler

# ──────────────────────────────────────────────────────────────────────────────
# [C1] Constants fixed by the lab manual
# ──────────────────────────────────────────────────────────────────────────────
FEATURES = ["x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "p", "q", "r"]
CLASS_NAMES = ["STRAIGHT", "TURN_ENTRY", "STEADY_TURN", "TURN_EXIT", "S_TURN"]
META_COLS = ["sample_id", "flight_id", "split", "window_order",
             "start_time_s", "end_time_s", "label", "class_id"]
SEQ_LEN, N_FEAT, N_CLASSES = 20, 12, 5
SEQ_COLS = [f"t{k:02d}_{f}" for k in range(SEQ_LEN) for f in FEATURES]
SPLITS = ["train", "validation", "test"]
EXPECTED_N = {"train": 1260, "validation": 270, "test": 270}
F_IDX = {f: i for i, f in enumerate(FEATURES)}

MODEL_KEYS = ["mlp", "flat", "lstm"]
MODEL_LABELS = {"mlp": "Current-state MLP", "flat": "Flattened-sequence MLP", "lstm": "LSTM network"}
MODEL_SHORT = {"mlp": "MLP · now", "flat": "MLP · 240", "lstm": "LSTM"}
MODEL_INPUT = {"mlp": "X[:, -1, :]  →  (N, 12)", "flat": "flatten  →  (N, 240)", "lstm": "sequence  →  (N, 20, 12)"}

# ──────────────────────────────────────────────────────────────────────────────
# [C2] Visual theme (shared by GUI + exported figures)
# ──────────────────────────────────────────────────────────────────────────────
THEME = dict(bg="#0b1020", panel="#10172b", card="#141d36", grid="#22305a",
             text="#e7ecff", muted="#8b98c2", accent="#38bdf8", accent2="#a78bfa",
             good="#34d399", bad="#fb7185")
CLASS_COLORS = ["#94a3b8", "#fbbf24", "#22d3ee", "#f472b6", "#a78bfa"]
MODEL_COLORS = {"mlp": "#fb7185", "flat": "#fbbf24", "lstm": "#38bdf8"}


def apply_mpl_theme() -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": THEME["card"], "axes.facecolor": THEME["card"],
        "savefig.facecolor": THEME["card"], "axes.edgecolor": THEME["grid"],
        "axes.labelcolor": THEME["muted"], "axes.titlecolor": THEME["text"],
        "axes.titleweight": "bold", "axes.titlesize": 11, "axes.labelsize": 9.5,
        "axes.grid": True, "grid.color": THEME["grid"], "grid.alpha": 0.55,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": THEME["muted"], "ytick.color": THEME["muted"],
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "text.color": THEME["text"],
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": THEME["text"],
        "font.family": ["DejaVu Sans"], "lines.linewidth": 1.8, "lines.solid_capstyle": "round",
    })


apply_mpl_theme()


# ──────────────────────────────────────────────────────────────────────────────
# [C3] Data loading, validation, train-only scaling
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class LabData:
    df: pd.DataFrame
    X_raw: Dict[str, np.ndarray]          # unscaled (N,20,12), physical units
    X: Dict[str, np.ndarray]              # train-standardised (N,20,12) float32
    y: Dict[str, np.ndarray]              # int64 class ids
    meta: Dict[str, pd.DataFrame]         # metadata kept *beside* X, never fed to models
    scaler: StandardScaler
    raw: Optional[pd.DataFrame] = None    # optional raw flights file
    checks: List[tuple] = field(default_factory=list)  # (ok, message)

    @property
    def shapes(self) -> Dict[str, tuple]:
        return {s: self.X[s].shape for s in SPLITS}

    def class_count_table(self) -> pd.DataFrame:
        t = pd.crosstab(self.df["label"], self.df["split"]).reindex(index=CLASS_NAMES, columns=SPLITS).fillna(0).astype(int)
        t.loc["TOTAL"] = t.sum()
        t["all"] = t.sum(axis=1)
        return t


def load_lab_data(seq_csv: str, raw_csv: Optional[str] = None) -> LabData:
    df = pd.read_csv(seq_csv)
    missing = [c for c in META_COLS + SEQ_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Sequences CSV is missing {len(missing)} expected columns, e.g. {missing[:5]}")
    df["split"] = df["split"].astype(str).str.strip().str.lower().replace({"val": "validation", "valid": "validation"})

    checks: List[tuple] = []
    X_raw, y, meta = {}, {}, {}
    for s in SPLITS:
        part = df[df["split"] == s]
        part = part.sort_values(["flight_id", "window_order"], kind="stable")
        X_raw[s] = part[SEQ_COLS].to_numpy(dtype=np.float32).reshape(-1, SEQ_LEN, N_FEAT)
        y[s] = part["class_id"].to_numpy(dtype=np.int64)
        meta[s] = part[META_COLS].reset_index(drop=True)
        ok = X_raw[s].shape == (EXPECTED_N[s], SEQ_LEN, N_FEAT)
        checks.append((ok, f"X_{s:<10} {X_raw[s].shape}  (expected {(EXPECTED_N[s], SEQ_LEN, N_FEAT)})"))

    # leakage check: each flight must live in exactly one split
    per_flight = df.groupby("flight_id")["split"].nunique()
    checks.append((bool((per_flight == 1).all()), f"Flight-level split: {len(per_flight)} flights, each in exactly one split"))
    checks.append((bool(np.array_equal(df["class_id"].map(dict(enumerate(CLASS_NAMES))), df["label"])),
                   "class_id ↔ label mapping matches 0..4 class order"))
    checks.append((bool(np.isfinite(df[SEQ_COLS].to_numpy()).all()), "No NaN / inf in the 240 feature columns"))

    # Standardise: fit on TRAIN time-steps only → (N*20, 12)
    scaler = StandardScaler().fit(X_raw["train"].reshape(-1, N_FEAT))
    X = {s: scaler.transform(X_raw[s].reshape(-1, N_FEAT)).reshape(-1, SEQ_LEN, N_FEAT).astype(np.float32)
         for s in SPLITS}
    checks.append((True, "StandardScaler fitted on training split only (25,200 time-steps × 12 features)"))

    raw = None
    if raw_csv and os.path.exists(raw_csv):
        raw = pd.read_csv(raw_csv)
    return LabData(df=df, X_raw=X_raw, X=X, y=y, meta=meta, scaler=scaler, raw=raw, checks=checks)


def autodetect_files(dirs: List[str]) -> tuple:
    seq = raw = None
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            fl = f.lower()
            if fl.endswith(".csv") and "sequences" in fl and seq is None:
                seq = os.path.join(d, f)
            elif fl.endswith(".csv") and "raw_flights" in fl and raw is None:
                raw = os.path.join(d, f)
    return seq, raw


# ──────────────────────────────────────────────────────────────────────────────
# [C4] Architecture configuration (perceptrons per layer are user-editable) + models
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class TrainConfig:
    # training protocol (lab manual §7)
    lr: float = 1e-3
    batch_size: int = 64
    max_epochs: int = 30
    patience: int = 4
    seed: int = 42
    use_gpu: bool = False
    # architecture — neurons ("perceptrons") per hidden layer
    mlp_hidden: Tuple[int, ...] = (32,)     # lab spec: one hidden layer of 32 ReLU units
    flat_hidden: Tuple[int, ...] = (64,)    # optional extension: size not fixed by the manual
    lstm_hidden: int = 32                   # lab spec: hidden_size = 32
    lstm_layers: int = 1                    # lab spec: num_layers = 1
    # uncertainty
    repeats: int = 1                        # >1 → train each model with seeds seed, seed+1, … for mean ± sd


LAB_SPEC = TrainConfig()


def parse_hidden(text: str) -> Tuple[int, ...]:
    """'64, 32' -> (64, 32).  '' or '0' -> ()  (no hidden layer = multinomial logistic regression)."""
    text = (text or "").replace(";", ",").replace(" ", ",")
    vals = [int(t) for t in text.split(",") if t.strip()]
    if any(v < 0 or v > 4096 for v in vals):
        raise ValueError("neurons per layer must be between 0 and 4096")
    return tuple(v for v in vals if v > 0)


def hidden_text(h: Tuple[int, ...]) -> str:
    return ", ".join(str(v) for v in h) if h else "0"


def layer_sizes(kind: str, cfg: TrainConfig) -> List[int]:
    if kind == "mlp":
        return [N_FEAT, *cfg.mlp_hidden, N_CLASSES]
    if kind == "flat":
        return [SEQ_LEN * N_FEAT, *cfg.flat_hidden, N_CLASSES]
    raise ValueError(kind)


def count_params(kind: str, cfg: TrainConfig) -> int:
    """Analytic parameter count (matches PyTorch), available before training."""
    if kind in ("mlp", "flat"):
        s = layer_sizes(kind, cfg)
        return int(sum(a * b + b for a, b in zip(s[:-1], s[1:])))
    H, L, p = cfg.lstm_hidden, cfg.lstm_layers, 0
    for layer in range(L):
        inp = N_FEAT if layer == 0 else H
        p += 4 * H * (inp + H) + 8 * H          # W_ih, W_hh and the two PyTorch bias vectors
    return int(p + H * N_CLASSES + N_CLASSES)


def arch_string(kind: str, cfg: TrainConfig) -> str:
    if kind in ("mlp", "flat"):
        return " → ".join(str(v) for v in layer_sizes(kind, cfg))
    return f"LSTM 12→{cfg.lstm_hidden}" + (f" ×{cfg.lstm_layers}" if cfg.lstm_layers > 1 else "") + " → 5"


def is_lab_spec(kind: str, cfg: TrainConfig) -> bool:
    if kind == "mlp":
        return tuple(cfg.mlp_hidden) == (32,)
    if kind == "lstm":
        return cfg.lstm_hidden == 32 and cfg.lstm_layers == 1
    return True  # flattened MLP is an optional extension with free size


def set_seeds(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(kind: str, cfg: TrainConfig):
    """All models accept the same (B, 20, 12) tensor; each selects what it is allowed to see."""
    import torch.nn as nn

    def mlp_stack(sizes):
        layers = []
        for a, b in zip(sizes[:-2], sizes[1:-1]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(sizes[-2], sizes[-1]))     # output layer: raw logits
        return nn.Sequential(*layers)

    class CurrentStateMLP(nn.Module):
        """DATUM → OUTPUT: sees only the newest observation X[:, -1, :] (12 numbers)."""
        def __init__(self):
            super().__init__()
            self.net = mlp_stack(layer_sizes("mlp", cfg))

        def forward(self, x):
            return self.net(x[:, -1, :])

    class FlattenedSequenceMLP(nn.Module):
        """DATUM_1 … DATUM_20 stacked into one 240-vector → OUTPUT."""
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Flatten(), mlp_stack(layer_sizes("flat", cfg)))

        def forward(self, x):
            return self.net(x)

    class ManeuverLSTM(nn.Module):
        """SEQUENCE OF DATUM → OUTPUT.  Lab spec: LSTM(12→32, 1 layer) → Linear(32, 5) on the last step.
        h0/c0 default to zeros for every sequence — no state carried across CSV rows."""
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=N_FEAT, hidden_size=cfg.lstm_hidden, num_layers=cfg.lstm_layers,
                                batch_first=True)
            self.classifier = nn.Linear(cfg.lstm_hidden, N_CLASSES)

        def forward(self, x):
            out, (h_n, c_n) = self.lstm(x)          # out: (B, 20, H)
            return self.classifier(out[:, -1, :])   # (B, 5) logits

    return {"mlp": CurrentStateMLP, "flat": FlattenedSequenceMLP, "lstm": ManeuverLSTM}[kind]()


# ──────────────────────────────────────────────────────────────────────────────
# [C5] Training protocol (lab manual §7) with timing
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class TrainResult:
    kind: str
    model: object
    history: Dict[str, List[float]]
    best_epoch: int
    epochs_run: int
    stopped_early: bool
    seconds: float                 # total wall-clock training time
    epoch_times: List[float]       # seconds per epoch (train + validation pass)
    n_params: int
    device: str
    arch: str
    cfg: TrainConfig
    infer_ms: float = 0.0          # time to predict the whole test set
    seed_seconds: List[float] = field(default_factory=list)   # training time of each repeat (if repeats > 1)

    @property
    def sec_per_epoch(self) -> float:
        return float(np.mean(self.epoch_times)) if self.epoch_times else 0.0


class StopRequested(Exception):
    pass


def train_model(kind: str, data: LabData, cfg: TrainConfig,
                on_epoch: Optional[Callable[[str, int, Dict[str, float]], None]] = None,
                should_stop: Optional[Callable[[], bool]] = None) -> TrainResult:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    set_seeds(cfg.seed)
    device = torch.device("cuda" if (cfg.use_gpu and torch.cuda.is_available()) else "cpu")
    model = build_model(kind, cfg).to(device)

    Xtr = torch.from_numpy(data.X["train"]).to(device)
    ytr = torch.from_numpy(data.y["train"]).to(device)
    Xva = torch.from_numpy(data.X["validation"]).to(device)
    yva = torch.from_numpy(data.y["validation"]).to(device)

    gen = torch.Generator().manual_seed(cfg.seed)  # reproducible per-epoch shuffling
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=cfg.batch_size, shuffle=True, generator=gen)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    crit = nn.CrossEntropyLoss()  # takes raw logits — no softmax before it

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    epoch_times: List[float] = []
    best_loss, best_epoch, best_state, wait = float("inf"), 0, None, 0
    stopped_early = False
    t0 = time.perf_counter()

    for epoch in range(1, cfg.max_epochs + 1):
        te = time.perf_counter()
        model.train()
        tot_loss, tot_correct, n = 0.0, 0, 0
        for xb, yb in loader:
            if should_stop and should_stop():
                raise StopRequested()
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            bs = yb.shape[0]
            tot_loss += loss.item() * bs
            tot_correct += (logits.argmax(1) == yb).sum().item()
            n += bs

        model.eval()
        with torch.inference_mode():
            vlog = model(Xva)
            vloss = crit(vlog, yva).item()
            vacc = (vlog.argmax(1) == yva).float().mean().item()

        hist["train_loss"].append(tot_loss / n)
        hist["train_acc"].append(tot_correct / n)
        hist["val_loss"].append(vloss)
        hist["val_acc"].append(vacc)
        epoch_times.append(time.perf_counter() - te)

        if vloss < best_loss:
            best_loss, best_epoch, wait = vloss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        if on_epoch:
            on_epoch(kind, epoch, {k: v[-1] for k, v in hist.items()} |
                     {"best_epoch": best_epoch, "wait": wait, "epoch_time": epoch_times[-1],
                      "elapsed": time.perf_counter() - t0})

        if wait >= cfg.patience:
            stopped_early = True
            break

    model.load_state_dict(best_state)  # restore lowest-validation-loss checkpoint
    model.eval()
    return TrainResult(kind=kind, model=model, history=hist, best_epoch=best_epoch,
                       epochs_run=len(hist["val_loss"]), stopped_early=stopped_early,
                       seconds=time.perf_counter() - t0, epoch_times=epoch_times,
                       n_params=sum(p.numel() for p in model.parameters()), device=str(device),
                       arch=arch_string(kind, cfg), cfg=copy.deepcopy(cfg))


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    import torch
    dev = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(dev))
        return torch.softmax(logits, dim=1).cpu().numpy()  # softmax only for reporting


def timed_predict(model, X: np.ndarray):
    t = time.perf_counter()
    p = predict_proba(model, X)
    return p, (time.perf_counter() - t) * 1000.0


# ──────────────────────────────────────────────────────────────────────────────
# [C6] Minimum-network search
# ──────────────────────────────────────────────────────────────────────────────
def cfg_with_size(kind: str, base: TrainConfig, size: int) -> TrainConfig:
    """One hidden layer of `size` neurons (0 = no hidden layer for the MLPs)."""
    if kind == "mlp":
        return replace(base, mlp_hidden=(size,) if size > 0 else ())
    if kind == "flat":
        return replace(base, flat_hidden=(size,) if size > 0 else ())
    return replace(base, lstm_hidden=max(1, size), lstm_layers=1)


def min_network_search(kinds: List[str], data: LabData, base: TrainConfig, sizes: List[int],
                       on_row: Optional[Callable[[Dict], None]] = None,
                       should_stop: Optional[Callable[[], bool]] = None) -> List[Dict]:
    """Train every (model, hidden size) pair with the normal protocol and record size / accuracy / time.
    Selection uses VALIDATION accuracy only — the test set is reported, never used to choose."""
    rows: List[Dict] = []
    for kind in kinds:
        for s in sizes:
            if kind == "lstm" and s <= 0:
                continue
            cfg = cfg_with_size(kind, base, s)
            r = train_model(kind, data, cfg, should_stop=should_stop)
            ev = evaluate(data.y["test"], predict_proba(r.model, data.X["test"]))
            row = dict(kind=kind, size=int(s), arch=r.arch, params=r.n_params,
                       val_acc=float(r.history["val_acc"][r.best_epoch - 1]),
                       val_loss=float(r.history["val_loss"][r.best_epoch - 1]),
                       test_acc=ev["accuracy"], test_f1=ev["macro_f1"], seconds=r.seconds,
                       n_val=int(len(data.y["validation"])),
                       best_epoch=r.best_epoch, epochs_run=r.epochs_run)
            rows.append(row)
            if on_row:
                on_row(row)
    return rows


def find_minimum(rows: List[Dict], target: float) -> Dict[str, Optional[Dict]]:
    """Smallest network (fewest parameters) per model whose validation accuracy ≥ target."""
    out: Dict[str, Optional[Dict]] = {}
    for k in MODEL_KEYS:
        ok = [r for r in rows if r["kind"] == k and r["val_acc"] >= target]
        out[k] = min(ok, key=lambda r: (r["params"], -r["val_acc"])) if ok else None
    return out


def cfg_from_minimum(base: TrainConfig, mins: Dict[str, Optional[Dict]]) -> TrainConfig:
    cfg = base
    for k, r in mins.items():
        if r is not None:
            cfg = cfg_with_size(k, cfg, r["size"])
    return cfg


# ──────────────────────────────────────────────────────────────────────────────
# [C7] Evaluation metrics
# ──────────────────────────────────────────────────────────────────────────────
def evaluate(y_true: np.ndarray, probs: np.ndarray) -> Dict:
    y_pred = probs.argmax(1)
    labels = list(range(N_CLASSES))
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": sup}, index=CLASS_NAMES)
    return dict(accuracy=float(accuracy_score(y_true, y_pred)), macro_precision=float(mp),
                macro_recall=float(mr), macro_f1=float(mf), per_class=per_class, cm=cm,
                y_pred=y_pred, probs=probs, ci=bootstrap_ci(y_true, y_pred))


# ── Uncertainty: error bars ───────────────────────────────────────────────────
def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000, level: float = 0.95,
                 seed: int = 0) -> Dict[str, np.ndarray]:
    """Percentile bootstrap over test windows (resampled with replacement), fully vectorised:
    every resample is a row of multinomial counts w, so all statistics are matrix products.
    Returns (lo, hi) for accuracy, macro-F1, and per-class F1 / recall."""
    n = len(y_true)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float32)      # (B, N)
    T = np.eye(N_CLASSES, dtype=np.float32)[y_true]                                    # (N, 5)
    P = np.eye(N_CLASSES, dtype=np.float32)[y_pred]
    tp, n_true, n_pred = w @ (T * P), w @ T, w @ P                                     # (B, 5)
    acc = tp.sum(1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.nan_to_num(2 * tp / (n_true + n_pred))
        rec = np.nan_to_num(tp / n_true)
    a = (1 - level) / 2 * 100
    q = lambda v: np.percentile(v, [a, 100 - a], axis=0)                                # noqa: E731
    return dict(accuracy=q(acc), macro_f1=q(f1.mean(1)), f1=q(f1), recall=q(rec), level=level, n=n)


def wilson_interval(p: float, n: int, z: float = 1.96) -> tuple:
    """95 % Wilson score interval for an accuracy measured on n windows."""
    if n <= 0:
        return p, p
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def attach_seed_runs(ev: Dict, runs: List[Dict], seconds: List[float]) -> Dict:
    """Store per-seed scores on the main evaluation dict (for mean ± sd error bars)."""
    ev["seeds"] = dict(accuracy=np.array([r["accuracy"] for r in runs]),
                       macro_f1=np.array([r["macro_f1"] for r in runs]),
                       f1=np.stack([r["per_class"]["f1"].to_numpy() for r in runs]),
                       recall=np.stack([r["per_class"]["recall"].to_numpy() for r in runs]),
                       seconds=np.array(seconds))
    return ev


ERR_MODES = {"auto": "auto", "boot": "95% bootstrap CI", "seed": "mean ± 1 sd over seeds", "none": "none"}


def resolve_err_mode(evals: Dict[str, Dict], mode: str = "auto") -> str:
    has_seeds = any(len(e.get("seeds", {}).get("accuracy", [])) > 1 for e in evals.values())
    if mode == "auto":
        return "seed" if has_seeds else "boot"
    if mode == "seed" and not has_seeds:
        return "boot"
    return mode


def metric_with_error(ev: Dict, metric: str, mode: str, cls: Optional[int] = None) -> tuple:
    """(centre, lower_err, upper_err) for metric in {'accuracy','macro_f1','f1','recall'}.
    mode 'seed' → mean ± sd across seeds; 'boot' → point estimate with bootstrap CI; 'none' → no bar."""
    if cls is None:
        point = ev[metric]
    else:
        point = float(ev["per_class"][metric].iloc[cls])
    sd = ev.get("seeds", {})
    if mode == "seed" and len(sd.get("accuracy", [])) > 1:
        v = sd[metric] if cls is None else sd[metric][:, cls]
        m, s_ = float(np.mean(v)), float(np.std(v, ddof=1))
        return m, s_, s_
    if mode == "boot" and "ci" in ev:
        lo, hi = ev["ci"][metric] if cls is None else ev["ci"][metric][:, cls]
        return point, max(0.0, point - float(lo)), max(0.0, float(hi) - point)
    return point, 0.0, 0.0


def format_with_error(ev: Dict, metric: str, mode: str = "auto") -> str:
    mode = resolve_err_mode({"_": ev}, mode)
    c, lo, hi = metric_with_error(ev, metric, mode)
    if mode == "seed":
        return f"{c:.4f} ± {lo:.4f}"
    if mode == "boot":
        return f"{c:.4f} [{c - lo:.3f}–{c + hi:.3f}]"
    return f"{c:.4f}"


def top_confusions(cm: np.ndarray, k: int = 3) -> List[tuple]:
    off = cm.copy().astype(int)
    np.fill_diagonal(off, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-off.ravel()), off.shape))[0]
    return [(CLASS_NAMES[i], CLASS_NAMES[j], int(off[i, j])) for i, j in idx[:k] if off[i, j] > 0]


# ──────────────────────────────────────────────────────────────────────────────
# [C8] Figures — each draws onto a supplied matplotlib Figure
# ──────────────────────────────────────────────────────────────────────────────
def _empty(fig, msg):
    fig.clear()
    ax = fig.add_subplot(111)
    ax.set_axis_off()
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=THEME["muted"], fontsize=11, transform=ax.transAxes)


def _time_axis():
    return np.arange(SEQ_LEN) / 10.0 - (SEQ_LEN - 1) / 10.0  # −1.9 s … 0.0 s


def plot_class_counts(fig, data: LabData):
    fig.clear()
    ax = fig.add_subplot(111)
    t = data.class_count_table().loc[CLASS_NAMES, SPLITS]
    x = np.arange(N_CLASSES)
    w = 0.26
    cols = [THEME["accent"], THEME["accent2"], "#34d399"]
    for i, s in enumerate(SPLITS):
        b = ax.bar(x + (i - 1) * w, t[s].values, w, color=cols[i], label=s, alpha=0.92, zorder=3)
        ax.bar_label(b, fontsize=7.5, color=THEME["muted"], padding=2)
    ax.set_xticks(x, [c.replace("_", "\n") for c in CLASS_NAMES])
    ax.set_ylabel("sequences")
    ax.set_title("Class balance per flight-level split")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    ax.set_ylim(0, t.values.max() * 1.25)
    fig.tight_layout()


def plot_temporal_examples(fig, data: LabData, split: str = "test", pick: int = 0):
    """Roll and yaw-rate r over the 20 observations — one example per class."""
    fig.clear()
    Xr, y = data.X_raw[split], data.y[split]
    t = _time_axis()
    axs = fig.subplots(2, N_CLASSES, sharex=True, sharey="row")
    for c in range(N_CLASSES):
        ids = np.flatnonzero(y == c)
        i = ids[pick % len(ids)]
        sid = data.meta[split].loc[i, "sample_id"]
        for row, feat, unit in ((0, "roll", "roll [rad]"), (1, "r", "yaw rate r [rad/s]")):
            ax = axs[row, c]
            v = Xr[i, :, F_IDX[feat]]
            ax.plot(t, v, color=CLASS_COLORS[c], marker="o", ms=2.6, zorder=3)
            ax.fill_between(t, 0, v, color=CLASS_COLORS[c], alpha=0.12, zorder=2)
            ax.axhline(0, color=THEME["muted"], lw=0.6, alpha=0.6)
            ax.scatter([t[0]], [v[0]], s=28, facecolor="none", edgecolor=THEME["text"], zorder=4)
            ax.scatter([t[-1]], [v[-1]], s=34, color=THEME["text"], zorder=4)
            if c == 0:
                ax.set_ylabel(unit)
            if row == 0:
                ax.set_title(f"{CLASS_NAMES[c]}\n{sid}", fontsize=9.5, color=CLASS_COLORS[c])
            else:
                ax.set_xlabel("time rel. to newest [s]")
    fig.suptitle("Temporal examples  ·  ○ oldest (t00)  ──▶  ● newest (t19)", color=THEME["text"], fontsize=11.5,
                 fontweight="bold")
    fig.tight_layout()


def plot_yaw_profiles(fig, data: LabData, split: str = "train"):
    """Mean |r| per class across the window (lab-manual Figure 1)."""
    fig.clear()
    ax = fig.add_subplot(111)
    t = _time_axis()
    absr = np.abs(data.X_raw[split][:, :, F_IDX["r"]])
    for c in range(N_CLASSES):
        m = absr[data.y[split] == c]
        mu, sd = m.mean(0), m.std(0)
        ax.plot(t, mu, color=CLASS_COLORS[c], label=CLASS_NAMES[c], lw=2.2)
        ax.fill_between(t, mu - sd, mu + sd, color=CLASS_COLORS[c], alpha=0.10)
    ax.set_xlabel("time relative to newest observation [s]   (oldest → newest)")
    ax.set_ylabel("|r|  [rad/s]")
    ax.set_title(f"Mean absolute yaw-rate profile per class  ({split} split, ±1 sd)")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()


def plot_final_overlap(fig, data: LabData, split: str = "train"):
    """Distribution of the final |r| and |roll| for the turning classes (lab-manual Figure 2)."""
    fig.clear()
    axs = fig.subplots(1, 2)
    for ax, feat, lab in ((axs[0], "r", "final |r|  [rad/s]"), (axs[1], "roll", "final |roll|  [rad]")):
        v = np.abs(data.X_raw[split][:, -1, F_IDX[feat]])
        bins = np.linspace(0, np.percentile(v, 99.5), 36)
        for c in range(1, N_CLASSES):
            ax.hist(v[data.y[split] == c], bins=bins, color=CLASS_COLORS[c], alpha=0.45, label=CLASS_NAMES[c],
                    histtype="stepfilled", edgecolor=CLASS_COLORS[c], linewidth=1.2)
        ax.set_xlabel(lab)
        ax.set_ylabel("count")
    axs[0].legend()
    fig.suptitle("A single final observation overlaps heavily across the four turning classes",
                 color=THEME["text"], fontsize=11.5, fontweight="bold")
    fig.tight_layout()


def plot_raw_flight(fig, raw: Optional[pd.DataFrame], flight_id: str):
    if raw is None:
        return _empty(fig, "Raw-flight CSV not loaded (optional)")
    fig.clear()
    f = raw[raw["flight_id"] == flight_id].sort_values("time_s")
    if f.empty:
        return _empty(fig, f"No records for {flight_id}")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], height_ratios=[1, 1])
    ax_xy = fig.add_subplot(gs[:, 0])
    ax_r = fig.add_subplot(gs[0, 1])
    ax_roll = fig.add_subplot(gs[1, 1], sharex=ax_r)
    colmap = {n: CLASS_COLORS[i] for i, n in enumerate(CLASS_NAMES)} | {"TRANSITION": "#475569"}
    colors = f["label"].map(colmap).fillna("#475569").to_numpy()
    from matplotlib.collections import LineCollection
    pts = f[["x", "y"]].to_numpy()
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    ax_xy.add_collection(LineCollection(segs, colors=colors[1:], linewidths=2.0))
    ax_xy.scatter(*pts[0], s=60, color=THEME["good"], zorder=5, label="start")
    ax_xy.scatter(*pts[-1], s=60, color=THEME["bad"], marker="s", zorder=5, label="end")
    ax_xy.autoscale()
    ax_xy.set_aspect("equal", adjustable="datalim")
    ax_xy.set_xlabel("x [m]")
    ax_xy.set_ylabel("y [m]")
    ax_xy.set_title(f"{flight_id}  ·  ground track ({f['split'].iloc[0]})")
    tt = f["time_s"].to_numpy()
    for ax, feat, lab in ((ax_r, "r", "r [rad/s]"), (ax_roll, "roll", "roll [rad]")):
        ax.scatter(tt, f[feat], c=colors, s=3.5, zorder=3, linewidths=0)
        ax.set_ylabel(lab)
    ax_roll.set_xlabel("time [s]")
    ax_r.set_title("Yaw rate and roll along the flight (colour = label)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=colmap[k], lw=3, label=k) for k in CLASS_NAMES + ["TRANSITION"]]
    ax_xy.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=7.5)
    fig.tight_layout()


def plot_history(fig, results: Dict[str, "TrainResult|dict"], focus: str = "lstm", live: bool = False):
    """Train/val cross-entropy vs epoch, best validation epoch marked (+ val accuracy on twin axis)."""
    fig.clear()
    hist = results.get(focus) if results else None
    if hist is None:
        return _empty(fig, "Train a model to see its loss curves")
    h = hist["history"] if isinstance(hist, dict) else hist.history
    best = hist["best_epoch"] if isinstance(hist, dict) else hist.best_epoch
    ax = fig.add_subplot(111)
    ep = np.arange(1, len(h["train_loss"]) + 1)
    col = MODEL_COLORS[focus]
    ax.plot(ep, h["train_loss"], color=col, lw=2.2, marker="o", ms=3.5, label="train loss")
    ax.plot(ep, h["val_loss"], color=THEME["text"], lw=2.0, ls="--", marker="s", ms=3.2, label="validation loss")
    ax.fill_between(ep, h["train_loss"], h["val_loss"], color=col, alpha=0.07)
    if best:
        ax.axvline(best, color=THEME["good"], lw=1.2, ls=":")
        ax.scatter([best], [h["val_loss"][best - 1]], s=110, facecolor="none", edgecolor=THEME["good"], lw=2, zorder=5)
        ax.annotate(f"best epoch {best}\nval loss {h['val_loss'][best - 1]:.3f}", (best, h["val_loss"][best - 1]),
                    xytext=(12, 18), textcoords="offset points", color=THEME["good"], fontsize=8.5,
                    arrowprops=dict(arrowstyle="-", color=THEME["good"], lw=0.8))
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax2 = ax.twinx()
    va = np.array(h["val_acc"])
    ci = np.array([wilson_interval(v, 270) for v in va]) * 100 if len(va) else np.zeros((0, 2))
    ax2.plot(ep, va * 100, color=THEME["accent2"], lw=1.3, alpha=0.8, label="val accuracy (±95% CI band)")
    if len(va):
        ax2.fill_between(ep, ci[:, 0], ci[:, 1], color=THEME["accent2"], alpha=0.12, lw=0)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("validation accuracy [%]", color=THEME["accent2"])
    ax2.tick_params(axis="y", colors=THEME["accent2"])
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(THEME["grid"])
    ax.set_xlim(0.5, max(len(ep), 2) + 0.5)
    l1, n1 = ax.get_legend_handles_labels()
    l2, n2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, n1 + n2, loc="upper right")
    ax.set_title(f"Training history — {MODEL_LABELS[focus]}" + ("   ·   live" if live else ""))
    fig.tight_layout()


def plot_confusion(fig, cm: Optional[np.ndarray], title: str, normalize: bool = False):
    if cm is None:
        return _empty(fig, "Evaluate a model to see its confusion matrix")
    fig.clear()
    ax = fig.add_subplot(111)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("q", [THEME["card"], "#1e3a8a", THEME["accent"], "#e0f2fe"])
    m = cm.astype(float)
    rown = m / np.clip(m.sum(1, keepdims=True), 1, None)
    shown = rown if normalize else m
    ax.imshow(rown, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            txt = f"{shown[i, j]:.2f}" if normalize else f"{int(shown[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=10.5, fontweight="bold" if i == j else "normal",
                    color="#0b1020" if rown[i, j] > 0.6 else THEME["text"])
    short = [c.replace("_", "\n") for c in CLASS_NAMES]
    ax.set_xticks(range(N_CLASSES), short)
    ax.set_yticks(range(N_CLASSES), short)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title + ("  (row-normalised)" if normalize else "  (counts)"))
    fig.tight_layout()


def _err_note(mode: str, evals: Dict[str, Dict]) -> str:
    if mode == "seed":
        n = max(len(e.get("seeds", {}).get("accuracy", [])) for e in evals.values())
        return f"error bars: mean ± 1 sd over {n} seeds"
    if mode == "boot":
        return "error bars: 95% bootstrap CI over test windows"
    return ""


def _err_note_full(evals, err_mode, mode):
    note = _err_note(mode, evals)
    if err_mode == "seed" and mode != "seed":
        note += "  (seed sd needs Repeats ≥ 2)"
    return note


def plot_comparison(fig, evals: Dict[str, Dict], err_mode: str = "auto"):
    if not evals:
        return _empty(fig, "Evaluate models to compare them")
    fig.clear()
    ax = fig.add_subplot(111)
    mode = resolve_err_mode(evals, err_mode)
    keys = [k for k in MODEL_KEYS if k in evals]
    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]
    x = np.arange(len(metrics))
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        st = [metric_with_error(evals[k], m, mode) for m, _ in metrics]
        c = np.array([v[0] for v in st])
        err = np.array([[v[1] for v in st], [v[2] for v in st]])
        xs = x + (i - (len(keys) - 1) / 2) * w
        ax.bar(xs, c, w * 0.92, color=MODEL_COLORS[k], label=MODEL_SHORT[k], zorder=3)
        if mode != "none":
            ax.errorbar(xs, c, yerr=err, fmt="none", ecolor=THEME["text"], elinewidth=1.4, capsize=5, capthick=1.4,
                        zorder=4)
        for xx, cc, hi in zip(xs, c, err[1]):
            ax.text(xx, cc + hi + 0.015, f"{cc:.3f}", ha="center", va="bottom", fontsize=8.5, color=THEME["text"])
    ax.axhline(0.2, color=THEME["muted"], ls=":", lw=1)
    ax.text(0.995, 0.205, "chance 0.20", color=THEME["muted"], fontsize=7.5, ha="right", va="bottom", zorder=6,
            transform=ax.get_yaxis_transform(), bbox=dict(fc=THEME["card"], ec="none", pad=1.5, alpha=0.85))
    ax.set_xticks(x, [n for _, n in metrics])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("test score")
    note = _err_note_full(evals, err_mode, mode)
    ax.set_title("Model comparison on held-out test flights" + (f"\n{note}" if note else ""), fontsize=10.5)
    ax.legend(loc="upper center", ncol=len(keys), fontsize=8)
    fig.tight_layout()


def plot_per_class_f1(fig, evals: Dict[str, Dict], err_mode: str = "auto"):
    if not evals:
        return _empty(fig, "Evaluate models to see per-class F1")
    fig.clear()
    ax = fig.add_subplot(111)
    mode = resolve_err_mode(evals, err_mode)
    keys = [k for k in MODEL_KEYS if k in evals]
    x = np.arange(N_CLASSES)
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        st = [metric_with_error(evals[k], "f1", mode, c) for c in range(N_CLASSES)]
        c = np.array([v[0] for v in st])
        err = np.array([[v[1] for v in st], [v[2] for v in st]])
        xs = x + (i - (len(keys) - 1) / 2) * w
        ax.bar(xs, c, w * 0.92, color=MODEL_COLORS[k], label=MODEL_SHORT[k], zorder=3)
        if mode != "none":
            ax.errorbar(xs, c, yerr=err, fmt="none", ecolor=THEME["text"], elinewidth=1.1, capsize=3, capthick=1.1,
                        zorder=4)
    ax.set_xticks(x, [c.replace("_", "\n") for c in CLASS_NAMES])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("F1 (test)")
    note = _err_note_full(evals, err_mode, mode)
    ax.set_title("Per-class F1 — where does history matter?" + (f"\n{note}" if note else ""), fontsize=10.5)
    ax.legend(ncol=len(keys), loc="upper center")
    fig.tight_layout()


def plot_timeline(fig, meta: pd.DataFrame, y_true: np.ndarray, preds: Dict[str, np.ndarray], flight_id: str,
                  x_axis: str = "end_time_s"):
    """True vs predicted maneuver class over chronological windows of one test flight."""
    if not preds:
        return _empty(fig, "Evaluate at least one model to build the tracking timeline")
    fig.clear()
    mask = (meta["flight_id"] == flight_id).to_numpy()
    sub = meta[mask]
    order = np.argsort(sub["window_order"].to_numpy(), kind="stable")
    xs = sub[x_axis].to_numpy()[order]
    yt = y_true[mask][order]
    keys = [k for k in MODEL_KEYS if k in preds]
    axs = fig.subplots(len(keys), 1, sharex=True, squeeze=False)[:, 0]
    for ax, k in zip(axs, keys):
        yp = preds[k][mask][order]
        ax.step(xs, yt, where="mid", color=THEME["text"], lw=5, alpha=0.18, label="true", zorder=2)
        ax.step(xs, yt, where="mid", color=THEME["text"], lw=1.0, alpha=0.6, zorder=2)
        ok = yp == yt
        ax.scatter(xs[ok], yp[ok], s=34, color=MODEL_COLORS[k], zorder=4, label="correct")
        ax.scatter(xs[~ok], yp[~ok], s=60, marker="X", color=THEME["bad"], edgecolor="#0b1020", lw=0.6, zorder=5,
                   label="wrong")
        for i in np.flatnonzero(~ok):
            ax.plot([xs[i], xs[i]], [yt[i], yp[i]], color=THEME["bad"], lw=0.8, alpha=0.6, zorder=3)
        ax.set_yticks(range(N_CLASSES), CLASS_NAMES, fontsize=7.5)
        ax.set_ylim(-0.6, N_CLASSES - 0.4)
        acc = ok.mean() if len(ok) else 0
        ax.set_title(f"{MODEL_LABELS[k]}  ·  {ok.sum()}/{len(ok)} windows correct ({acc:.0%})", fontsize=10,
                     color=MODEL_COLORS[k], loc="left")
        for tick, c in zip(ax.get_yticklabels(), CLASS_COLORS):
            tick.set_color(c)
    axs[0].legend(loc="upper right", ncol=3, bbox_to_anchor=(1, 1.32))
    axs[-1].set_xlabel("window end time [s]" if x_axis == "end_time_s" else "window order")
    fig.suptitle(f"Maneuver tracking timeline — test flight {flight_id}", color=THEME["text"], fontsize=11.5,
                 fontweight="bold")
    fig.tight_layout()


def plot_window_inspector(fig, x_raw: np.ndarray, true_c: int, probs: Dict[str, np.ndarray], sample_id: str):
    """One window: roll & r trace + per-model class probabilities."""
    fig.clear()
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1])
    ax = fig.add_subplot(gs[0, 0])
    t = _time_axis()
    ax.plot(t, x_raw[:, F_IDX["r"]], color=THEME["accent"], marker="o", ms=3, label="r [rad/s]")
    ax.plot(t, x_raw[:, F_IDX["roll"]], color=THEME["accent2"], marker="s", ms=3, label="roll [rad]")
    ax.axhline(0, color=THEME["muted"], lw=0.6)
    ax.set_xlabel("time rel. to newest [s]  (oldest → newest)")
    ax.set_title(f"{sample_id}  ·  true: {CLASS_NAMES[true_c]}", color=CLASS_COLORS[true_c])
    ax.legend(loc="best")
    axp = fig.add_subplot(gs[0, 1])
    keys = [k for k in MODEL_KEYS if k in probs]
    if not keys:
        axp.set_axis_off()
        axp.text(0.5, 0.5, "No trained models", ha="center", va="center", color=THEME["muted"])
    else:
        yy = np.arange(N_CLASSES)
        h = 0.8 / len(keys)
        for i, k in enumerate(keys):
            axp.barh(yy + (i - (len(keys) - 1) / 2) * h, probs[k], h * 0.9, color=MODEL_COLORS[k],
                     label=MODEL_SHORT[k], zorder=3)
        axp.set_yticks(yy, CLASS_NAMES, fontsize=8)
        axp.get_yticklabels()[true_c].set_fontweight("bold")
        axp.get_yticklabels()[true_c].set_color(CLASS_COLORS[true_c])
        axp.invert_yaxis()
        axp.set_xlim(0, 1)
        axp.set_xlabel("softmax probability")
        axp.set_title("Model beliefs", pad=26)
        axp.legend(loc="lower right", bbox_to_anchor=(1.0, 1.06), ncol=len(keys), fontsize=7.5)
    fig.tight_layout()


# ──────────────────────────────────────────────────────────────────────────────
# [C9] Figures: network diagrams, confusion comparison, training time, minimum network
# ──────────────────────────────────────────────────────────────────────────────
CLASS_ABBR = ["STRAIGHT", "ENTRY", "STEADY", "EXIT", "S-TURN"]


def _arrow(ax, xy_from, xy_to, color, lw=1.3, style="-|>"):
    ax.annotate("", xy=xy_to, xytext=xy_from, arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                                               shrinkA=0, shrinkB=0, mutation_scale=11))


def _draw_mlp(ax, kind: str, cfg: TrainConfig, title: str):
    from matplotlib.collections import LineCollection
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1.04)
    ax.set_axis_off()
    sizes = layer_sizes(kind, cfg)
    col = MODEL_COLORS[kind]
    xs = np.linspace(0.30, 0.86, len(sizes))
    cols = []
    for li, (x, s) in enumerate(zip(xs, sizes)):
        if s <= 9:
            ys = np.linspace(0.5 + 0.04 * (s - 1), 0.5 - 0.04 * (s - 1), s)
            trunc = False
        else:
            ys = np.r_[np.linspace(0.84, 0.60, 4), np.linspace(0.40, 0.16, 4)]
            trunc = True
        cols.append((x, ys, trunc))
    segs = []
    for (x1, y1, _), (x2, y2, _) in zip(cols[:-1], cols[1:]):
        segs += [[(x1, a), (x2, b)] for a in y1 for b in y2]
    ax.add_collection(LineCollection(segs, colors=col, linewidths=0.6, alpha=0.16, zorder=1))
    for li, (x, ys, trunc) in enumerate(cols):
        last = li == len(cols) - 1
        if li == 0:
            fc = ["#64748b"] * len(ys)
        elif last:
            fc = CLASS_COLORS[:len(ys)]
        else:
            fc = [col] * len(ys)
        ax.scatter([x] * len(ys), ys, s=95, c=fc, edgecolors=THEME["text"], linewidths=0.6, zorder=3)
        if trunc:
            ax.text(x, 0.5, "⋮", ha="center", va="center", fontsize=15, color=THEME["muted"])
        if li == 0:
            name = f"input\n{sizes[0]}"
        elif last:
            name = "output\n5 logits"
        else:
            name = f"hidden {li}\n{sizes[li]} · ReLU"
        ax.text(x, -0.04, name, ha="center", va="top", fontsize=8.5, color=THEME["muted"])
        if last:
            for y, c in zip(ys, range(len(ys))):
                ax.text(x + 0.025, y, CLASS_NAMES[c], va="center", fontsize=7.5, color=CLASS_COLORS[c])
    # input description, following the whiteboard picture
    if kind == "mlp":
        ax.text(0.13, 0.5, "DATUM (t19 only)\n[x, y, z,\n ẋ, ẏ, ż,\n φ, θ, ψ,\n p, q, r]", ha="center", va="center",
                fontsize=8.5, color=THEME["text"], family="DejaVu Sans Mono",
                bbox=dict(boxstyle="round,pad=0.5", fc=THEME["panel"], ec=THEME["grid"]))
    else:
        for i in range(10):
            y = 0.86 - i * 0.075
            lab = f"datum {i + 1}" if i < 3 else ("⋮" if i < 9 else "datum 20")
            if 3 <= i < 9 and i != 6:
                continue
            ax.text(0.13, y if i != 6 else 0.53, lab, ha="center", va="center", fontsize=8,
                    color=THEME["text"] if lab != "⋮" else THEME["muted"],
                    bbox=None if lab == "⋮" else dict(boxstyle="round,pad=0.3", fc=THEME["panel"], ec=THEME["grid"]))
        ax.text(0.13, 0.06, "20 × 12 → flatten → 240", ha="center", fontsize=8, color=THEME["muted"])
    _arrow(ax, (0.215, 0.5), (xs[0] - 0.03, 0.5), THEME["muted"])
    ax.set_title(title, loc="left", color=col, fontsize=10.5, fontweight="bold")


def _draw_lstm(ax, cfg: TrainConfig, title: str):
    from matplotlib.patches import FancyBboxPatch
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 1.04)
    ax.set_axis_off()
    col = MODEL_COLORS["lstm"]
    steps = ["t00", "t01", "t02", "⋯", "t18", "t19"]
    xs = np.linspace(0.13, 0.60, len(steps))
    H, L = cfg.lstm_hidden, cfg.lstm_layers
    ax.text(0.005, 0.525, "h₀=0\nc₀=0", ha="left", va="center", fontsize=7.5, color=THEME["muted"])
    for i, (x, s) in enumerate(zip(xs, steps)):
        if s == "⋯":
            ax.text(x, 0.53, "⋯", ha="center", va="center", fontsize=18, color=THEME["muted"])
        else:
            ax.add_patch(FancyBboxPatch((x - 0.035, 0.41), 0.07, 0.24, boxstyle="round,pad=0.006,rounding_size=0.02",
                                        fc=THEME["panel"], ec=col, lw=1.6, zorder=3))
            ax.text(x, 0.53, f"LSTM\nH={H}" + (f"\n×{L}" if L > 1 else ""), ha="center", va="center",
                    fontsize=8, color=THEME["text"], zorder=4)
            ax.text(x, 0.12, f"datum\n{s}", ha="center", va="center", fontsize=7.5, color=THEME["muted"],
                    bbox=dict(boxstyle="round,pad=0.3", fc=THEME["panel"], ec=THEME["grid"]))
            _arrow(ax, (x, 0.20), (x, 0.405), THEME["muted"], lw=1.0)
        if i < len(steps) - 1:
            _arrow(ax, (x + 0.037, 0.58), (xs[i + 1] - 0.037, 0.58), col, lw=1.2)
            _arrow(ax, (x + 0.037, 0.47), (xs[i + 1] - 0.037, 0.47), THEME["accent2"], lw=1.0)
    _arrow(ax, (0.06, 0.58), (xs[0] - 0.037, 0.58), col, lw=1.0)
    _arrow(ax, (0.06, 0.47), (xs[0] - 0.037, 0.47), THEME["accent2"], lw=1.0)
    ax.text(0.20, 0.86, "──▶ h_t  hidden state", fontsize=8, color=col)
    ax.text(0.36, 0.86, "──▶ c_t  cell state", fontsize=8, color=THEME["accent2"])
    xl = 0.73
    ax.add_patch(FancyBboxPatch((xl - 0.05, 0.45), 0.10, 0.16, boxstyle="round,pad=0.006,rounding_size=0.02",
                                fc=THEME["panel"], ec=THEME["text"], lw=1.2))
    ax.text(xl, 0.53, f"Linear\n{H} → 5", ha="center", va="center", fontsize=8.5)
    _arrow(ax, (xs[-1] + 0.037, 0.53), (xl - 0.052, 0.53), col, lw=1.5)
    ax.text((xs[-1] + xl) / 2, 0.56, "h₂₀", ha="center", fontsize=8, color=col)
    ys = np.linspace(0.69, 0.37, 5)
    for c, y in enumerate(ys):
        ax.scatter([0.86], [y], s=95, color=CLASS_COLORS[c], edgecolors=THEME["text"], linewidths=0.6, zorder=3)
        ax.text(0.885, y, CLASS_NAMES[c], va="center", fontsize=7.5, color=CLASS_COLORS[c])
        ax.plot([xl + 0.05, 0.85], [0.53, y], color=THEME["text"], lw=0.6, alpha=0.3)
    ax.text(0.86, -0.04, "output\n5 logits", ha="center", va="top", fontsize=8.5, color=THEME["muted"])
    ax.text(0.34, -0.04, "SEQUENCE OF DATUM → reads 20 steps in order; memory (h_t, c_t) carries temporal correlation",
            ha="center", va="top", fontsize=8, color=THEME["muted"])
    ax.set_title(title, loc="left", color=col, fontsize=10.5, fontweight="bold")


def plot_architecture(fig, cfg: TrainConfig, kinds: Optional[List[str]] = None, heading: Optional[str] = None,
                      notes: Optional[Dict[str, str]] = None):
    """Neuron-level diagram of each requested model, with layer sizes and parameter counts."""
    kinds = [k for k in (kinds or MODEL_KEYS)]
    if not kinds:
        return _empty(fig, "No network to draw")
    fig.clear()
    axs = fig.subplots(len(kinds), 1, squeeze=False)[:, 0]
    for ax, k in zip(axs, kinds):
        spec = "" if is_lab_spec(k, cfg) else "   ⚠ differs from lab spec"
        t = f"{MODEL_LABELS[k]}   ·   {arch_string(k, cfg)}   ·   {count_params(k, cfg):,} trainable parameters{spec}"
        if notes and notes.get(k):
            t += f"   ·   {notes[k]}"
        (_draw_lstm(ax, cfg, t) if k == "lstm" else _draw_mlp(ax, k, cfg, t))
    if heading:
        fig.suptitle(heading, color=THEME["text"], fontsize=12, fontweight="bold")
    fig.tight_layout()


def plot_confusion_compare(fig, evals: Dict[str, Dict]):
    """All models' row-normalised confusion matrices side by side. Green frame = the model that estimates
    that maneuver best (highest recall); last panel = recall table with ★ on the per-class winner."""
    keys = [k for k in MODEL_KEYS if k in evals]
    if not keys:
        return _empty(fig, "Evaluate models to compare their confusion matrices")
    fig.clear()
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    cmap = LinearSegmentedColormap.from_list("q", [THEME["card"], "#1e3a8a", THEME["accent"], "#e0f2fe"])
    rec = np.array([[evals[k]["per_class"]["recall"].iloc[c] for k in keys] for c in range(N_CLASSES)])
    best = rec.max(1)
    gs = fig.add_gridspec(1, len(keys) + 1, width_ratios=[1] * len(keys) + [0.55 + 0.22 * len(keys)], wspace=0.35)
    for j, k in enumerate(keys):
        ax = fig.add_subplot(gs[0, j])
        cm = evals[k]["cm"].astype(float)
        rn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
        ax.imshow(rn, cmap=cmap, vmin=0, vmax=1)
        ax.grid(False)
        for i in range(N_CLASSES):
            for jj in range(N_CLASSES):
                ax.text(jj, i, f"{rn[i, jj]:.2f}" if rn[i, jj] > 0 else "·", ha="center", va="center", fontsize=8,
                        fontweight="bold" if i == jj else "normal",
                        color="#0b1020" if rn[i, jj] > 0.6 else THEME["muted"] if rn[i, jj] == 0 else THEME["text"])
        wins = 0
        for c in range(N_CLASSES):
            if len(keys) > 1 and rec[c, j] >= best[c] - 1e-9:
                wins += 1
                ax.add_patch(Rectangle((c - 0.47, c - 0.47), 0.94, 0.94, fill=False, ec=THEME["good"], lw=2.4))
        ax.set_xticks(range(N_CLASSES), CLASS_ABBR, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticks(range(N_CLASSES), CLASS_ABBR if j == 0 else [""] * N_CLASSES, fontsize=7.5)
        if j:
            ax.tick_params(axis="y", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        e = evals[k]
        ax.set_title(f"{MODEL_SHORT[k]}\nacc {e['accuracy']:.3f} · F1 {e['macro_f1']:.3f}"
                     + (f"\nbest on {wins}/5 maneuvers" if len(keys) > 1 else ""),
                     color=MODEL_COLORS[k], fontsize=9.5)
        r = rec[:, j]
        ax.set_xlabel(f"easiest: {CLASS_ABBR[int(r.argmax())]} {r.max():.2f}\nhardest: {CLASS_ABBR[int(r.argmin())]} "
                      f"{r.min():.2f}", fontsize=8)
        if j == 0:
            ax.set_ylabel("true maneuver")
    ax = fig.add_subplot(gs[0, -1])
    ax.imshow(rec, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    for c in range(N_CLASSES):
        for j in range(len(keys)):
            star = " ★" if (len(keys) > 1 and rec[c, j] >= best[c] - 1e-9) else ""
            e_ = evals[keys[j]]
            m_ = resolve_err_mode({keys[j]: e_})
            _, lo_, hi_ = metric_with_error(e_, "recall", m_, c)
            pm = f"\n±{(lo_ + hi_) / 2:.2f}" if (lo_ + hi_) > 0 else ""
            ax.text(j, c, f"{rec[c, j]:.2f}{star}{pm}", ha="center", va="center", fontsize=8,
                    fontweight="bold" if star else "normal", color="#0b1020" if rec[c, j] > 0.6 else THEME["text"])
    ax.set_xticks(range(len(keys)), [MODEL_SHORT[k] for k in keys], rotation=30, ha="right", fontsize=8)
    for t, k in zip(ax.get_xticklabels(), keys):
        t.set_color(MODEL_COLORS[k])
    ax.set_yticks(range(N_CLASSES), CLASS_ABBR, fontsize=8)
    for t, c in zip(ax.get_yticklabels(), CLASS_COLORS):
        t.set_color(c)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Recall per maneuver\n★ = best-estimated by", fontsize=9.5)
    winner = max(keys, key=lambda k: (evals[k]["macro_f1"], evals[k]["accuracy"]))
    fig.suptitle(f"Which model estimates each maneuver best?   Overall winner: {MODEL_LABELS[winner]} "
                 f"(macro-F1 {evals[winner]['macro_f1']:.3f})", color=THEME["text"], fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.78, bottom=0.25)


def class_winners(evals: Dict[str, Dict]) -> List[tuple]:
    """[(class, best model key(s), recall)] — used by GUI text and report."""
    keys = [k for k in MODEL_KEYS if k in evals]
    out = []
    for c in range(N_CLASSES):
        r = {k: float(evals[k]["per_class"]["recall"].iloc[c]) for k in keys}
        if not r:
            continue
        m = max(r.values())
        out.append((CLASS_NAMES[c], [k for k, v in r.items() if v >= m - 1e-9], m))
    return out


def plot_training_time(fig, results: Dict[str, TrainResult]):
    keys = [k for k in MODEL_KEYS if k in results]
    if not keys:
        return _empty(fig, "Train models to see training time")
    fig.clear()
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1, 1.4]))
    secs = [results[k].seconds for k in keys]
    sds = [float(np.std(results[k].seed_seconds, ddof=1)) if len(results[k].seed_seconds) > 1 else 0.0 for k in keys]
    means = [float(np.mean(results[k].seed_seconds)) if len(results[k].seed_seconds) > 1 else s_
             for k, s_ in zip(keys, secs)]
    b = ax1.bar(range(len(keys)), means, color=[MODEL_COLORS[k] for k in keys], zorder=3, width=0.6)
    if any(sds):
        ax1.errorbar(range(len(keys)), means, yerr=sds, fmt="none", ecolor=THEME["text"], capsize=6, elinewidth=1.4,
                     zorder=4)
    for i, (k, m, sd) in enumerate(zip(keys, means, sds)):
        ax1.text(i, m + sd + max(means) * 0.03, (f"{m:.2f} ± {sd:.2f} s" if sd else f"{m:.2f} s") +
                 f"\n{results[k].epochs_run} ep · {results[k].sec_per_epoch * 1000:.0f} ms/ep",
                 ha="center", va="bottom", fontsize=8, color=THEME["text"])
    secs = [m + sd for m, sd in zip(means, sds)]
    ax1.set_xticks(range(len(keys)), [f"{MODEL_SHORT[k]}\n{results[k].n_params:,} params" for k in keys], fontsize=8)
    ax1.set_ylim(0, max(secs) * 1.45 if max(secs) > 0 else 1)
    ax1.set_ylabel("total training time [s]")
    ax1.set_title("Wall-clock training time (incl. validation)" + ("\nerror bars: ± 1 sd over seeds" if any(sds) else ""),
                  fontsize=10.5)
    for k in keys:
        r = results[k]
        cum = np.cumsum(r.epoch_times)
        ep = np.arange(1, len(cum) + 1)
        ax2.plot(ep, cum, color=MODEL_COLORS[k], marker="o", ms=3, label=MODEL_SHORT[k])
        if r.best_epoch:
            ax2.scatter([r.best_epoch], [cum[r.best_epoch - 1]], s=90, facecolor="none", edgecolor=THEME["good"],
                        lw=1.8, zorder=5)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("cumulative time [s]")
    ax2.set_title("Time vs epoch   (◯ = best-validation epoch)")
    ax2.legend()
    fig.tight_layout()


def plot_min_network(fig, rows: List[Dict], target: float):
    if not rows:
        return _empty(fig, "Run the minimum-network search to see size vs accuracy")
    fig.clear()
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.6, 1]))
    mins = find_minimum(rows, target)
    for k in MODEL_KEYS:
        rs = sorted([r for r in rows if r["kind"] == k], key=lambda r: r["params"])
        if not rs:
            continue
        p = [r["params"] for r in rs]
        va = np.array([r["val_acc"] for r in rs])
        ci = np.array([wilson_interval(r["val_acc"], r.get("n_val", 270)) for r in rs])
        ax1.errorbar(p, va, yerr=[va - ci[:, 0], ci[:, 1] - va], color=MODEL_COLORS[k], marker="o", ms=5,
                     capsize=3, elinewidth=1, label=f"{MODEL_SHORT[k]} · val")
        ax1.plot(p, [r["test_acc"] for r in rs], color=MODEL_COLORS[k], ls=":", lw=1.2, alpha=0.7)
        for r in rs:
            ax1.annotate(str(r["size"]), (r["params"], r["val_acc"]), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=7, color=THEME["muted"])
        ax2.plot(p, [r["seconds"] for r in rs], color=MODEL_COLORS[k], marker="o", ms=4, label=MODEL_SHORT[k])
        m = mins.get(k)
        if m:
            ax1.scatter([m["params"]], [m["val_acc"]], s=260, marker="*", color=THEME["good"], edgecolor="#0b1020",
                        zorder=6)
            ax1.annotate(f"min {MODEL_SHORT[k]}: {m['arch']}\n{m['params']:,} params", (m["params"], m["val_acc"]),
                         xytext={"mlp": (12, -30), "flat": (14, 22), "lstm": (-16, -40)}[k], textcoords="offset points",
                         ha="right" if k == "lstm" else "left", fontsize=8, color=MODEL_COLORS[k],
                         arrowprops=dict(arrowstyle="-", color=MODEL_COLORS[k], lw=0.7))
    ax1.axhline(target, color=THEME["good"], ls="--", lw=1)
    ax1.text(0.01, target + 0.01, f"target {target:.0%} (validation)",
             transform=ax1.get_yaxis_transform(), color=THEME["good"], fontsize=8)
    ax1.set_xscale("log")
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel("trainable parameters (log)   ·   labels = neurons in hidden layer")
    ax1.set_ylabel("accuracy   (solid = validation, dotted = test)")
    ax1.set_title("Network size vs accuracy — ★ = smallest network meeting the target\n"
                  "error bars: 95% Wilson interval of validation accuracy (n = 270 windows)", fontsize=10.5)
    ax1.legend(loc="lower right")
    ax2.set_xscale("log")
    ax2.set_xlabel("trainable parameters (log)")
    ax2.set_ylabel("training time [s]")
    ax2.set_title("Cost of each size")
    ax2.legend()
    fig.tight_layout()



# ──────────────────────────────────────────────────────────────────────────────
# [C10] Report text + export of every artefact
# ──────────────────────────────────────────────────────────────────────────────
def reflection_markdown(evals: Dict[str, Dict], results: Dict[str, "TrainResult"],
                        search_rows: Optional[List[Dict]] = None, target: Optional[float] = None) -> str:
    def conf_text(k):
        if k not in evals:
            return f"*{MODEL_LABELS[k]} not evaluated yet.*"
        tc = top_confusions(evals[k]["cm"], 4)
        if not tc:
            return f"{MODEL_LABELS[k]} made no off-diagonal errors on the test set."
        return "; ".join(f"**{a} → {b}** ({n})" for a, b, n in tc)

    def score(k):
        return (f"{evals[k]['accuracy']:.1%} accuracy, macro-F1 {evals[k]['macro_f1']:.3f}"
                if k in evals else "not trained")

    s = ["## Results summary", ""]
    s += ["| Model | Architecture | Params | Test acc | Macro-P | Macro-R | Macro-F1 | Best epoch | Train time |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in MODEL_KEYS:
        if k in evals:
            e, r = evals[k], results.get(k)
            s.append(f"| {MODEL_LABELS[k]} | `{getattr(r, 'arch', '–')}` | {getattr(r, 'n_params', 0):,} | "
                     f"{format_with_error(e, 'accuracy')} | {e['macro_precision']:.3f} | {e['macro_recall']:.3f} | "
                     f"{format_with_error(e, 'macro_f1')} | {getattr(r, 'best_epoch', '–')} | "
                     f"{getattr(r, 'seconds', 0):.2f} s ({getattr(r, 'epochs_run', 0)} ep) |")
    if evals:
        m_ = resolve_err_mode(evals)
        s += ["", f"*Uncertainty: {ERR_MODES[m_]}" + (" (point estimate [lower–upper])" if m_ == "boot" else "") + ".*"]
        s += ["", "### Which model estimates each maneuver best? (test recall)", ""]
        for cls, ks, rc in class_winners(evals):
            s.append(f"- **{cls}** → {', '.join(MODEL_LABELS[k] for k in ks)} (recall {rc:.2f})")
        for k in MODEL_KEYS:
            if k in evals:
                r = evals[k]["per_class"]["recall"]
                s.append(f"- {MODEL_LABELS[k]}: easiest **{r.idxmax()}** ({r.max():.2f}), "
                         f"hardest **{r.idxmin()}** ({r.min():.2f})")
    if search_rows and target is not None:
        s += ["", f"### Minimum network (validation accuracy ≥ {target:.0%})", ""]
        for k, m in find_minimum(search_rows, target).items():
            if any(r["kind"] == k for r in search_rows):
                s.append(f"- {MODEL_LABELS[k]}: " + (f"`{m['arch']}` — {m['params']:,} params, val {m['val_acc']:.3f},"
                                                       f" test {m['test_acc']:.3f}, {m['seconds']:.2f} s"
                                                       if m else "no tested size reached the target"))
    s += ["", "## Reflection", "",
          "**1. Why is the LSTM input (20, 12) rather than (12,)?**  ",
          "Each label describes how the maneuver *evolves* over a two-second window (rising, level, falling or "
          "sign-reversing yaw rate). A single 12-value snapshot cannot show a trend: TURN_ENTRY and TURN_EXIT can "
          "end with almost identical yaw rate and bank angle. Giving the LSTM 20 time steps × 12 features lets it "
          "see the history that defines the class.", "",
          "**2. What are h_t and c_t — are they the maneuver label?**  ",
          "No. h_t (hidden state) and c_t (cell state) are learned internal memory vectors (32 values each in the lab "
          "model) that the LSTM updates at every step from the current observation and the previous memory. They are "
          "neither the physical quadcopter state nor the label; the label comes from the Linear(H→5) layer applied to "
          "the final output. Both start at zero for every independent sequence.", "",
          "**3. Which classes did the current-state MLP confuse? Why?**  ",
          f"Current-state MLP: {score('mlp')}. Largest confusions: {conf_text('mlp')}. STRAIGHT is easy because its "
          "final yaw rate and roll are near zero, but the four turning classes have overlapping final yaw-rate / "
          "bank-angle distributions and random turn direction, so one snapshot cannot tell whether the turn is being "
          "entered, held, exited or reversed.", "",
          "**4. Which classes did the LSTM confuse?**  ",
          f"LSTM: {score('lstm')}. Largest confusions: {conf_text('lstm')}. Remaining errors are typically between "
          "neighbouring phases whose trends are weak or noisy within the window (e.g. a slow entry vs. a steady turn).",
          "",
          "**5. Does an LSTM always beat a feedforward network that sees the whole sequence?**  ",
          (f"No. The flattened-sequence MLP (240 inputs) reached {score('flat')}, compared with the LSTM's "
           f"{score('lstm')}. " if "flat" in evals else "No. ") +
          "Both receive identical history; they only differ in *how* they process it. For a short fixed-length "
          "window a sufficiently large MLP can learn the mapping directly. Recurrence helps more with long or "
          "variable-length sequences and parameter sharing over time, but it does not guarantee higher accuracy. "
          "The key contrast in this lab is *snapshot vs. history*, not *MLP vs. LSTM*.", "",
          "## Limitations", "",
          "Synthetic, pedagogical data with simplified coordinated-turn kinematics. Results do not establish that the "
          "same model would work on a real quadcopter; 'tracking' here means successive window-level predictions "
          "along each test flight."]
    return "\n".join(s)


def predictions_frame(meta: pd.DataFrame, y_true: np.ndarray, evals: Dict[str, Dict]) -> pd.DataFrame:
    out = meta[["sample_id", "flight_id", "window_order", "end_time_s", "label"]].copy()
    out["class_id"] = y_true
    for k in MODEL_KEYS:
        if k in evals:
            out[f"pred_{k}"] = [CLASS_NAMES[i] for i in evals[k]["y_pred"]]
            out[f"conf_{k}"] = evals[k]["probs"].max(1).round(4)
    return out.sort_values(["flight_id", "window_order"])


def export_all(out_dir: str, data: LabData, results: Dict[str, TrainResult], evals: Dict[str, Dict],
               search_rows: Optional[List[Dict]] = None, target: Optional[float] = None,
               run_log: Optional[List[Dict]] = None, cfg: Optional[TrainConfig] = None, dpi: int = 150) -> List[str]:
    """Write every figure, metric table, prediction file, checkpoint and the report."""
    import json
    from matplotlib.figure import Figure
    os.makedirs(out_dir, exist_ok=True)
    files: List[str] = []

    def save(name, fn, size=(11, 5.5)):
        f = Figure(figsize=size, dpi=dpi)
        fn(f)
        path = os.path.join(out_dir, name)
        f.savefig(path, bbox_inches="tight")
        files.append(path)

    save("00_class_counts.png", lambda f: plot_class_counts(f, data))
    arch_cfg = cfg or (next(iter(results.values())).cfg if results else LAB_SPEC)
    save("00b_network_architectures.png", lambda f: plot_architecture(f, arch_cfg), (13, 11))
    for k, r in results.items():
        save(f"01_training_history_{k}.png", lambda f, k=k: plot_history(f, results, k))
    if results:
        save("01b_training_time.png", lambda f: plot_training_time(f, results))
    for k, e in evals.items():
        save(f"02_confusion_{k}_counts.png", lambda f, e=e, k=k: plot_confusion(f, e["cm"], MODEL_LABELS[k]), (7, 6))
        save(f"02_confusion_{k}_normalised.png", lambda f, e=e, k=k: plot_confusion(f, e["cm"], MODEL_LABELS[k], True),
             (7, 6))
    if evals:
        save("02b_confusion_comparison.png", lambda f: plot_confusion_compare(f, evals), (15, 5.6))
        save("03_model_comparison.png", lambda f: plot_comparison(f, evals))
        save("03b_per_class_f1.png", lambda f: plot_per_class_f1(f, evals))
    save("04_temporal_examples.png", lambda f: plot_temporal_examples(f, data), (14, 6))
    save("04b_yaw_rate_profiles.png", lambda f: plot_yaw_profiles(f, data))
    save("04c_final_observation_overlap.png", lambda f: plot_final_overlap(f, data))
    preds = {k: e["y_pred"] for k, e in evals.items()}
    if preds:
        for fid in sorted(data.meta["test"]["flight_id"].unique()):
            save(f"05_timeline_{fid}.png", lambda f, fid=fid: plot_timeline(f, data.meta["test"], data.y["test"], preds, fid),
                 (13, 2.4 + 2.2 * len(preds)))
    if search_rows and target is not None:
        save("06_min_network_search.png", lambda f: plot_min_network(f, search_rows, target), (13, 5.5))
        mins = find_minimum(search_rows, target)
        found = [k for k, m in mins.items() if m]
        if found:
            save("06b_minimum_networks.png",
                 lambda f: plot_architecture(f, cfg_from_minimum(LAB_SPEC, mins), found,
                                             f"Minimum networks reaching ≥ {target:.0%} validation accuracy"),
                 (13, 3.6 * len(found) + 0.6))
        pd.DataFrame(search_rows).to_csv(os.path.join(out_dir, "min_network_search.csv"), index=False,
                                         float_format="%.4f")

    rows = []
    for k in MODEL_KEYS:
        if k in evals:
            e, r = evals[k], results.get(k)
            rows.append(dict(model=MODEL_LABELS[k], architecture=getattr(r, "arch", None),
                             params=getattr(r, "n_params", None), accuracy=e["accuracy"],
                             macro_precision=e["macro_precision"], macro_recall=e["macro_recall"],
                             macro_f1=e["macro_f1"], best_epoch=getattr(r, "best_epoch", None),
                             epochs_run=getattr(r, "epochs_run", None), train_seconds=getattr(r, "seconds", None),
                             sec_per_epoch=getattr(r, "sec_per_epoch", None),
                             test_inference_ms=getattr(r, "infer_ms", None),
                             acc_ci95_lo=float(e["ci"]["accuracy"][0]), acc_ci95_hi=float(e["ci"]["accuracy"][1]),
                             f1_ci95_lo=float(e["ci"]["macro_f1"][0]), f1_ci95_hi=float(e["ci"]["macro_f1"][1]),
                             n_seeds=len(e.get("seeds", {}).get("accuracy", [])) or 1,
                             acc_seed_mean=float(np.mean(e["seeds"]["accuracy"])) if "seeds" in e else None,
                             acc_seed_sd=float(np.std(e["seeds"]["accuracy"], ddof=1))
                             if "seeds" in e and len(e["seeds"]["accuracy"]) > 1 else None,
                             f1_seed_mean=float(np.mean(e["seeds"]["macro_f1"])) if "seeds" in e else None,
                             f1_seed_sd=float(np.std(e["seeds"]["macro_f1"], ddof=1))
                             if "seeds" in e and len(e["seeds"]["macro_f1"]) > 1 else None))
            e["per_class"].to_csv(os.path.join(out_dir, f"per_class_{k}.csv"), float_format="%.4f")
            pd.DataFrame(e["cm"], index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(
                os.path.join(out_dir, f"confusion_{k}.csv"))
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False, float_format="%.4f")
        predictions_frame(data.meta["test"], data.y["test"], evals).to_csv(
            os.path.join(out_dir, "test_predictions.csv"), index=False)
    if run_log:
        pd.DataFrame(run_log).to_csv(os.path.join(out_dir, "experiment_log.csv"), index=False, float_format="%.4f")
    data.class_count_table().to_csv(os.path.join(out_dir, "class_counts.csv"))
    with open(os.path.join(out_dir, "training_history.json"), "w") as fh:
        json.dump({k: dict(r.history, best_epoch=r.best_epoch, epoch_times=r.epoch_times, seconds=r.seconds,
                           arch=r.arch) for k, r in results.items()}, fh, indent=2)
    with open(os.path.join(out_dir, "scaler_train_only.json"), "w") as fh:
        json.dump(dict(features=FEATURES, mean=data.scaler.mean_.tolist(), scale=data.scaler.scale_.tolist()), fh,
                  indent=2)
    if results:
        import torch
        for k, r in results.items():
            torch.save(r.model.state_dict(), os.path.join(out_dir, f"{k}_best_val_checkpoint.pt"))
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("# Option-1 Quadcopter Temporal Maneuver Recognition — Results\n\n")
        fh.write("Shapes: " + ", ".join(f"X_{s} {data.X[s].shape}" for s in SPLITS) + "\n\n")
        fh.write(reflection_markdown(evals, results, search_rows, target))
    return files
