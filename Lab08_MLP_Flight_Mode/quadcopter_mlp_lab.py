#!/usr/bin/env python3
"""
Intelligent Systems Lab (BS Mechatronics & Control Engineering, 7th Semester, UET Lahore)
Part (c): MLP Classification for Quadcopter Flight-Mode Recognition

Features:
- Strict 12-feature state snapshot classification (0 = STRAIGHT, 1 = GENTLE TURN)
- Built-in Synthetic Quadcopter Flight Generator + CSV Loader
- Strict 35/7/8 flight-level split with explicit disjoint flight_id verification
- Training-only standardization (scale = 1.0 if std == 0)
- Linear baselines (Part a: Logistic Regression, Part b: Linear SVM, Optional: |r| / r^2 LR)
- PyTorch MLP with runtime-editable hidden layers (0..5), per-layer neuron counts,
  ReLU vs. Linear (Identity) toggle, Adam, BCEWithLogitsLoss, and early stopping
- Automated Minimum Architecture Finder with complexity-vs-performance visualization
- All 5 required Lab Figures + Combined Results Table + PNG/CSV export + Conceptual Guide
"""

import copy
import os
import sys
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.svm import LinearSVC

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# =============================================================================
# CONSTANTS & DATA STRUCTURES
# =============================================================================

STATE_FEATURES = [
    "x", "y", "z",
    "vx", "vy", "vz",
    "phi", "theta", "psi",
    "p", "q", "r",
]
EXCLUDED_COLUMNS = ["flight_id", "time", "segment_index"]
CLASS_NAMES = ["STRAIGHT (0)", "GENTLE TURN (1)"]


@dataclass
class SplitData:
    source_desc: str
    seed: int
    noise_std: float
    df_raw: pd.DataFrame
    train_flights: List
    val_flights: List
    test_flights: List
    X_train_raw: np.ndarray
    X_val_raw: np.ndarray
    X_test_raw: np.ndarray
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    scale: np.ndarray
    disjoint_ok: bool


@dataclass
class TrainConfig:
    lr: float = 0.001
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 300
    patience: int = 20
    seed: int = 42
    activation: str = "ReLU"  # "ReLU" or "Linear"


@dataclass
class ModelResult:
    name: str
    category: str  # "baseline", "lab_mlp", "custom_mlp", "sweep_mlp", "fe_baseline"
    architecture_str: str
    hidden_sizes: List[int] = field(default_factory=list)
    activation: str = "N/A"
    num_params: int = 0
    best_epoch: int = 0
    best_val_loss: Optional[float] = None
    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    val_metrics: Dict = field(default_factory=dict)
    test_metrics: Dict = field(default_factory=dict)
    model_obj: object = None
    extra_feature_mode: Optional[str] = None  # None, "|r|", or "r^2"
    extra_mean: float = 0.0
    extra_scale: float = 1.0


# =============================================================================
# DATA GENERATION, LOADING & STRICT FLIGHT-LEVEL PREPROCESSING
# =============================================================================

def generate_synthetic_flights(
    n_flights: int = 50,
    samples_per_flight: int = 80,
    noise_std: float = 0.04,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic 12-state quadcopter flight snapshots.
    - STRAIGHT (0): lies near (phi, r) = (0, 0)
    - GENTLE TURN (1): symmetric left (-) and right (+) turns in (phi, r)
      with physically coordinated attitude/velocity states.
    """
    rng = np.random.default_rng(seed)
    rows = []
    dt = 0.1

    for fid in range(1, n_flights + 1):
        # Balance segments per flight: straight, left turn, right turn
        n_straight = samples_per_flight // 2
        n_left = (samples_per_flight - n_straight) // 2
        n_right = samples_per_flight - n_straight - n_left

        # Randomize segment order per flight
        segments = [("straight", n_straight), ("left", n_left), ("right", n_right)]
        rng.shuffle(segments)

        x, y, z = rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(8, 15)
        psi = rng.uniform(-np.pi, np.pi)
        v_cruise = rng.uniform(3.5, 6.0)
        t = 0.0

        for seg_type, count in segments:
            if seg_type == "straight":
                phi_nom = 0.0
                r_nom = 0.0
                label = 0
            elif seg_type == "left":
                phi_nom = -rng.uniform(0.22, 0.42)
                r_nom = -rng.uniform(0.09, 0.18)
                label = 1
            else:
                phi_nom = rng.uniform(0.22, 0.42)
                r_nom = rng.uniform(0.09, 0.18)
                label = 1

            for _ in range(count):
                phi = phi_nom + rng.normal(0.0, noise_std * 1.4)
                r = r_nom + rng.normal(0.0, noise_std * 0.65)
                theta = -0.08 + rng.normal(0.0, noise_std * 0.5)
                psi = ((psi + r * dt + np.pi) % (2 * np.pi)) - np.pi

                p = rng.normal(0.0, noise_std * 0.8) + 0.15 * (phi_nom - phi)
                q = rng.normal(0.0, noise_std * 0.5)

                vx = v_cruise * np.cos(psi) + rng.normal(0.0, noise_std * 2.0)
                vy = v_cruise * np.sin(psi) + rng.normal(0.0, noise_std * 2.0)
                vz = rng.normal(0.0, noise_std * 1.0)

                x += vx * dt
                y += vy * dt
                z += vz * dt

                rows.append({
                    "flight_id": fid,
                    "time": round(t, 3),
                    "x": x + rng.normal(0.0, noise_std),
                    "y": y + rng.normal(0.0, noise_std),
                    "z": z + rng.normal(0.0, noise_std),
                    "vx": vx,
                    "vy": vy,
                    "vz": vz,
                    "phi": phi,
                    "theta": theta,
                    "psi": psi,
                    "p": p,
                    "q": q,
                    "r": r,
                    "label": label,
                })
                t += dt

    return pd.DataFrame(rows)


def prepare_flight_split(
    df: pd.DataFrame,
    seed: int = 42,
    source_desc: str = "Synthetic",
    noise_std: float = 0.04,
) -> SplitData:
    """
    Strictly split by flight_id (70/15/15 -> 35/7/8 for 50 flights).
    Verify disjointness and standardize using TRAINING rows only.
    """
    required_cols = set(STATE_FEATURES + ["flight_id", "label"])
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    unique_flights = sorted(df["flight_id"].unique().tolist())
    n_total = len(unique_flights)
    if n_total < 3:
        raise ValueError("Dataset must contain at least 3 distinct flight_id values.")

    rng = np.random.default_rng(seed)
    shuffled_flights = list(unique_flights)
    rng.shuffle(shuffled_flights)

    if n_total == 50:
        n_train, n_val = 35, 7
    else:
        n_train = max(1, int(round(0.70 * n_total)))
        n_val = max(1, int(round(0.15 * n_total)))
        if n_train + n_val >= n_total:
            n_val = 1
            n_train = n_total - 2

    train_flights = sorted(shuffled_flights[:n_train])
    val_flights = sorted(shuffled_flights[n_train:n_train + n_val])
    test_flights = sorted(shuffled_flights[n_train + n_val:])

    # Explicit disjointness verification
    s_tr, s_va, s_te = set(train_flights), set(val_flights), set(test_flights)
    disjoint_ok = (
        len(s_tr & s_va) == 0
        and len(s_tr & s_te) == 0
        and len(s_va & s_te) == 0
        and len(s_tr | s_va | s_te) == n_total
    )

    df_tr = df[df["flight_id"].isin(s_tr)]
    df_va = df[df["flight_id"].isin(s_va)]
    df_te = df[df["flight_id"].isin(s_te)]

    X_tr_raw = df_tr[STATE_FEATURES].to_numpy(dtype=np.float32)
    X_va_raw = df_va[STATE_FEATURES].to_numpy(dtype=np.float32)
    X_te_raw = df_te[STATE_FEATURES].to_numpy(dtype=np.float32)

    y_tr = df_tr["label"].to_numpy(dtype=np.int64)
    y_va = df_va["label"].to_numpy(dtype=np.int64)
    y_te = df_te["label"].to_numpy(dtype=np.int64)

    # Fit mean & std on TRAINING rows only; if std == 0, set scale = 1.0
    mean = X_tr_raw.mean(axis=0)
    std = X_tr_raw.std(axis=0, ddof=0)
    scale = np.where(std == 0.0, 1.0, std).astype(np.float32)

    X_tr = ((X_tr_raw - mean) / scale).astype(np.float32)
    X_va = ((X_va_raw - mean) / scale).astype(np.float32)
    X_te = ((X_te_raw - mean) / scale).astype(np.float32)

    return SplitData(
        source_desc=source_desc,
        seed=seed,
        noise_std=noise_std,
        df_raw=df.copy(),
        train_flights=train_flights,
        val_flights=val_flights,
        test_flights=test_flights,
        X_train_raw=X_tr_raw,
        X_val_raw=X_va_raw,
        X_test_raw=X_te_raw,
        X_train=X_tr,
        X_val=X_va,
        X_test=X_te,
        y_train=y_tr,
        y_val=y_va,
        y_test=y_te,
        mean=mean,
        std=std,
        scale=scale,
        disjoint_ok=disjoint_ok,
    )


# =============================================================================
# MODELS & METRICS
# =============================================================================

class QuadcopterMLP(nn.Module):
    """
    Configurable Feedforward MLP:
    12 -> [hidden_sizes with ReLU or Identity] -> 1 logit
    """
    def __init__(self, input_dim: int, hidden_sizes: List[int], activation: str = "ReLU"):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = input_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            if activation == "ReLU":
                layers.append(nn.ReLU())
            else:
                layers.append(nn.Identity())
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_arch_string(hidden_sizes: List[int], activation: str = "ReLU") -> str:
    if not hidden_sizes:
        return "12 -> 1 (0 hidden)"
    act_tag = "ReLU" if activation == "ReLU" else "Lin"
    mid = " -> ".join(f"{h} {act_tag}" for h in hidden_sizes)
    return f"12 -> {mid} -> 1"


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> Dict:
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    try:
        roc_auc = float(roc_auc_score(y_true, y_score))
    except ValueError:
        roc_auc = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        "accuracy": acc,
        "straight_p": float(prec[0]),
        "straight_r": float(rec[0]),
        "straight_f1": float(f1[0]),
        "turn_p": float(prec[1]),
        "turn_r": float(rec[1]),
        "turn_f1": float(f1[1]),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": roc_auc,
        "cm": cm,
    }


def set_all_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_logistic_regression(split: SplitData, seed: int = 42) -> ModelResult:
    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(split.X_train, split.y_train)

    val_prob = clf.predict_proba(split.X_val)[:, 1]
    val_pred = (val_prob >= 0.5).astype(int)
    test_prob = clf.predict_proba(split.X_test)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)

    return ModelResult(
        name="Logistic Regression (a)",
        category="baseline",
        architecture_str="Linear (12 -> sigmoid)",
        hidden_sizes=[],
        activation="Sigmoid",
        num_params=13,
        val_metrics=compute_classification_metrics(split.y_val, val_pred, val_prob),
        test_metrics=compute_classification_metrics(split.y_test, test_pred, test_prob),
        model_obj=clf,
    )


def train_linear_svm(split: SplitData, seed: int = 42) -> ModelResult:
    clf = LinearSVC(C=1.0, max_iter=10000, random_state=seed)
    clf.fit(split.X_train, split.y_train)

    # Standard SVM rule: decision_function >= 0; use decision_function for ROC-AUC
    val_score = clf.decision_function(split.X_val)
    val_pred = (val_score >= 0.0).astype(int)
    test_score = clf.decision_function(split.X_test)
    test_pred = (test_score >= 0.0).astype(int)

    return ModelResult(
        name="Linear SVM (b)",
        category="baseline",
        architecture_str="Linear (w^T x + b, hinge)",
        hidden_sizes=[],
        activation="None (Margin)",
        num_params=13,
        val_metrics=compute_classification_metrics(split.y_val, val_pred, val_score),
        test_metrics=compute_classification_metrics(split.y_test, test_pred, test_score),
        model_obj=clf,
    )


def train_fe_logistic_regression(
    split: SplitData, mode: str = "|r|", seed: int = 42
) -> ModelResult:
    """Optional extension: Logistic Regression with manually engineered |r| or r^2."""
    r_idx = STATE_FEATURES.index("r")
    if mode == "|r|":
        f_tr = np.abs(split.X_train_raw[:, r_idx])
        f_va = np.abs(split.X_val_raw[:, r_idx])
        f_te = np.abs(split.X_test_raw[:, r_idx])
    else:
        f_tr = split.X_train_raw[:, r_idx] ** 2
        f_va = split.X_val_raw[:, r_idx] ** 2
        f_te = split.X_test_raw[:, r_idx] ** 2

    f_mean = float(f_tr.mean())
    f_std = float(f_tr.std(ddof=0))
    f_scale = 1.0 if f_std == 0.0 else f_std

    X_tr = np.column_stack([split.X_train, (f_tr - f_mean) / f_scale])
    X_va = np.column_stack([split.X_val, (f_va - f_mean) / f_scale])
    X_te = np.column_stack([split.X_test, (f_te - f_mean) / f_scale])

    clf = LogisticRegression(max_iter=2000, random_state=seed)
    clf.fit(X_tr, split.y_train)

    val_prob = clf.predict_proba(X_va)[:, 1]
    val_pred = (val_prob >= 0.5).astype(int)
    test_prob = clf.predict_proba(X_te)[:, 1]
    test_pred = (test_prob >= 0.5).astype(int)

    return ModelResult(
        name=f"LR + {mode} (Extension)",
        category="fe_baseline",
        architecture_str=f"Linear (12 + {mode} -> sigmoid)",
        hidden_sizes=[],
        activation="Sigmoid",
        num_params=14,
        val_metrics=compute_classification_metrics(split.y_val, val_pred, val_prob),
        test_metrics=compute_classification_metrics(split.y_test, test_pred, test_prob),
        model_obj=clf,
        extra_feature_mode=mode,
        extra_mean=f_mean,
        extra_scale=f_scale,
    )


def train_mlp_model(
    split: SplitData,
    name: str,
    category: str,
    hidden_sizes: List[int],
    cfg: TrainConfig,
    progress_cb=None,
) -> ModelResult:
    """
    Fresh random initialization, Adam, BCEWithLogitsLoss, early stopping on val loss.
    """
    set_all_seeds(cfg.seed)
    model = QuadcopterMLP(len(STATE_FEATURES), hidden_sizes, activation=cfg.activation)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    X_tr_t = torch.from_numpy(split.X_train)
    y_tr_t = torch.from_numpy(split.y_train.astype(np.float32))
    X_va_t = torch.from_numpy(split.X_val)
    y_va_t = torch.from_numpy(split.y_val.astype(np.float32))
    X_te_t = torch.from_numpy(split.X_test)

    batch_size = min(cfg.batch_size, len(split.X_train))
    train_ds = TensorDataset(X_tr_t, y_tr_t)
    gen = torch.Generator()
    gen.manual_seed(cfg.seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)

    train_losses: List[float] = []
    val_losses: List[float] = []

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        # Full train and val BCE loss at epoch end
        model.eval()
        with torch.no_grad():
            tr_loss = float(criterion(model(X_tr_t), y_tr_t).item())
            va_loss = float(criterion(model(X_va_t), y_va_t).item())

        train_losses.append(tr_loss)
        val_losses.append(va_loss)

        if va_loss < best_val_loss - 1e-7:
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if progress_cb is not None and (epoch % 10 == 0 or epoch == 1 or no_improve >= cfg.patience):
            progress_cb(epoch, cfg.max_epochs, tr_loss, va_loss)

        if no_improve >= cfg.patience:
            break

    # Restore best validation-loss checkpoint
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_prob = torch.sigmoid(model(X_va_t)).numpy()
        test_prob = torch.sigmoid(model(X_te_t)).numpy()

    val_pred = (val_prob >= 0.5).astype(int)
    test_pred = (test_prob >= 0.5).astype(int)

    return ModelResult(
        name=name,
        category=category,
        architecture_str=format_arch_string(hidden_sizes, cfg.activation),
        hidden_sizes=list(hidden_sizes),
        activation=cfg.activation,
        num_params=count_parameters(model),
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        train_losses=train_losses,
        val_losses=val_losses,
        val_metrics=compute_classification_metrics(split.y_val, val_pred, val_prob),
        test_metrics=compute_classification_metrics(split.y_test, test_pred, test_prob),
        model_obj=model,
    )


def predict_on_standardized_grid(res: ModelResult, X_std: np.ndarray, split: SplitData) -> np.ndarray:
    """Return predicted probability (or sigmoid-scaled SVM decision) on standardized grid."""
    if isinstance(res.model_obj, QuadcopterMLP):
        res.model_obj.eval()
        with torch.no_grad():
            logits = res.model_obj(torch.from_numpy(X_std.astype(np.float32)))
            return torch.sigmoid(logits).numpy()
    elif isinstance(res.model_obj, LogisticRegression):
        if res.extra_feature_mode is not None:
            r_idx = STATE_FEATURES.index("r")
            r_raw = X_std[:, r_idx] * split.scale[r_idx] + split.mean[r_idx]
            extra = np.abs(r_raw) if res.extra_feature_mode == "|r|" else (r_raw ** 2)
            extra_std = (extra - res.extra_mean) / res.extra_scale
            X_in = np.column_stack([X_std, extra_std])
            return res.model_obj.predict_proba(X_in)[:, 1]
        return res.model_obj.predict_proba(X_std)[:, 1]
    elif isinstance(res.model_obj, LinearSVC):
        scores = res.model_obj.decision_function(X_std)
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -20, 20)))
    return np.zeros(len(X_std))


# =============================================================================
# BACKGROUND WORKER THREADS (NON-BLOCKING GUI)
# =============================================================================

class TrainingWorker(QThread):
    progress = pyqtSignal(int, str)
    model_done = pyqtSignal(object)
    finished_all = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, tasks: List[dict], split: SplitData, cfg: TrainConfig):
        super().__init__()
        self.tasks = tasks
        self.split = split
        self.cfg = cfg

    def run(self):
        try:
            total = len(self.tasks)
            for idx, task in enumerate(self.tasks):
                kind = task["kind"]
                name = task["name"]
                base_pct = int((idx / max(1, total)) * 100)
                self.progress.emit(base_pct, f"Training {name} ({idx + 1}/{total})...")

                if kind == "lr":
                    res = train_logistic_regression(self.split, seed=self.cfg.seed)
                elif kind == "svm":
                    res = train_linear_svm(self.split, seed=self.cfg.seed)
                elif kind == "fe_lr":
                    res = train_fe_logistic_regression(
                        self.split, mode=task.get("mode", "|r|"), seed=self.cfg.seed
                    )
                elif kind == "mlp":
                    def cb(ep, max_ep, tr_l, va_l, _i=idx, _t=total, _n=name):
                        sub = (_i + ep / max(1, max_ep)) / max(1, _t)
                        self.progress.emit(
                            min(99, int(sub * 100)),
                            f"{_n} | Epoch {ep}/{max_ep} | Train BCE: {tr_l:.4f} | Val BCE: {va_l:.4f}",
                        )

                    res = train_mlp_model(
                        self.split,
                        name=name,
                        category=task["category"],
                        hidden_sizes=task["hidden_sizes"],
                        cfg=self.cfg,
                        progress_cb=cb,
                    )
                else:
                    continue

                self.model_done.emit(res)

            self.progress.emit(100, "Training complete.")
            self.finished_all.emit(f"Finished {total} model(s) successfully.")
        except Exception as exc:
            self.error.emit(f"{exc}\n{traceback.format_exc()}")


class SweepWorker(QThread):
    progress = pyqtSignal(int, str)
    finished_sweep = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, arch_list: List[List[int]], split: SplitData, cfg: TrainConfig):
        super().__init__()
        self.arch_list = arch_list
        self.split = split
        self.cfg = cfg

    def run(self):
        try:
            results: List[ModelResult] = []
            total = len(self.arch_list)
            for idx, hidden in enumerate(self.arch_list):
                label = "0-hidden" if not hidden else str(hidden)
                pct = int((idx / max(1, total)) * 100)
                self.progress.emit(pct, f"Sweep ({idx + 1}/{total}): Architecture {label}...")
                res = train_mlp_model(
                    self.split,
                    name=f"Sweep {label}",
                    category="sweep_mlp",
                    hidden_sizes=hidden,
                    cfg=self.cfg,
                )
                results.append(res)
            self.progress.emit(100, "Minimum Architecture Sweep complete.")
            self.finished_sweep.emit(results)
        except Exception as exc:
            self.error.emit(f"{exc}\n{traceback.format_exc()}")


# =============================================================================
# MATPLOTLIB EMBEDDING HELPER
# =============================================================================

class MplPanel(QWidget):
    def __init__(self, figsize=(8, 5), dpi=100, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, dpi=dpi)
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)


# =============================================================================
# MAIN APPLICATION WINDOW
# =============================================================================

class QuadcopterMLPLabApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "UET Lahore Intelligent Systems Lab | Part (c): Quadcopter MLP Flight-Mode Recognition"
        )
        self.resize(1380, 880)

        self.split: Optional[SplitData] = None
        self.results: Dict[str, ModelResult] = {}
        self.sweep_results: List[ModelResult] = []
        self.min_viable_result: Optional[ModelResult] = None
        self.layer_spinboxes: List[QSpinBox] = []
        self.worker: Optional[QThread] = None

        self._apply_modern_style()
        self._build_ui()
        # Generate default synthetic dataset immediately so the app works out-of-the-box
        self._on_generate_synthetic()

    def _apply_modern_style(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #f4f6f9; }
            QTabWidget::pane { border: 1px solid #cfd8dc; background: #ffffff; border-radius: 4px; }
            QTabBar::tab {
                background: #e3e8ee; color: #263238; padding: 9px 16px;
                margin-right: 2px; border-top-left-radius: 4px; border-top-right-radius: 4px;
                font-weight: 600;
            }
            QTabBar::tab:selected { background: #1565c0; color: #ffffff; }
            QGroupBox {
                font-weight: 600; border: 1px solid #cfd8dc; border-radius: 6px;
                margin-top: 10px; padding-top: 10px; background: #fafbfc;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; color: #0d47a1; }
            QPushButton {
                background-color: #1565c0; color: white; border: none;
                padding: 7px 14px; border-radius: 4px; font-weight: 600;
            }
            QPushButton:hover { background-color: #1976d2; }
            QPushButton:disabled { background-color: #90a4ae; }
            QPushButton#secondaryBtn { background-color: #455a64; }
            QPushButton#secondaryBtn:hover { background-color: #546e7a; }
            QPushButton#accentBtn { background-color: #2e7d32; }
            QPushButton#accentBtn:hover { background-color: #388e3c; }
            QTableWidget { gridline-color: #e0e0e0; background: #ffffff; }
            QHeaderView::section {
                background-color: #eceff1; color: #263238; padding: 5px;
                font-weight: 600; border: 1px solid #cfd8dc;
            }
            QProgressBar {
                border: 1px solid #b0bec5; border-radius: 4px; text-align: center;
                height: 20px; background: #eceff1;
            }
            QProgressBar::chunk { background-color: #1565c0; }
        """)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # Header Banner
        banner = QLabel(
            "BS Mechatronics & Control Engineering (7th Sem, UET Lahore) — "
            "Part (c): MLP Classification for Quadcopter Flight-Mode Recognition"
        )
        banner.setFont(QFont("Segoe UI", 12, QFont.Bold))
        banner.setStyleSheet(
            "background-color: #0d47a1; color: white; padding: 10px 14px; border-radius: 4px;"
        )
        main_layout.addWidget(banner)

        # 5 Tabs
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, stretch=1)

        self._build_tab1_data()
        self._build_tab2_trainer()
        self._build_tab3_min_finder()
        self._build_tab4_figures()
        self._build_tab5_report()

        # Global Progress Bar & Status
        status_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.status_label = QLabel("Ready.")
        self.status_label.setMinimumWidth(420)
        status_row.addWidget(self.progress_bar, stretch=1)
        status_row.addWidget(self.status_label, stretch=1)
        main_layout.addLayout(status_row)

    # -------------------------------------------------------------------------
    # TAB 1: DATA & SPLIT VERIFICATION
    # -------------------------------------------------------------------------
    def _build_tab1_data(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        top_row = QHBoxLayout()

        # Synthetic Generator Box
        gen_box = QGroupBox("Built-in Synthetic Quadcopter Flight Generator (50 Flights)")
        gen_form = QFormLayout(gen_box)
        self.spn_data_seed = QSpinBox()
        self.spn_data_seed.setRange(0, 99999)
        self.spn_data_seed.setValue(42)

        self.spn_noise = QDoubleSpinBox()
        self.spn_noise.setRange(0.0, 0.5)
        self.spn_noise.setSingleStep(0.01)
        self.spn_noise.setDecimals(3)
        self.spn_noise.setValue(0.040)

        self.spn_samples_per_flight = QSpinBox()
        self.spn_samples_per_flight.setRange(20, 300)
        self.spn_samples_per_flight.setValue(80)

        btn_gen = QPushButton("Generate 50 Synthetic Flights")
        btn_gen.clicked.connect(self._on_generate_synthetic)

        gen_form.addRow("Random Seed:", self.spn_data_seed)
        gen_form.addRow("Measurement Noise Std:", self.spn_noise)
        gen_form.addRow("Samples / Flight:", self.spn_samples_per_flight)
        gen_form.addRow(btn_gen)
        top_row.addWidget(gen_box, stretch=1)

        # CSV Loader Box
        csv_box = QGroupBox("Load Existing Lab CSV Dataset")
        csv_layout = QVBoxLayout(csv_box)
        csv_info = QLabel(
            "Required columns: flight_id, 12 state features "
            "(x, y, z, vx, vy, vz, phi, theta, psi, p, q, r), and label (0/1).\n"
            "Excluded automatically from model inputs: flight_id, time, segment_index."
        )
        csv_info.setWordWrap(True)
        btn_csv = QPushButton("Load CSV File...")
        btn_csv.setObjectName("secondaryBtn")
        btn_csv.clicked.connect(self._on_load_csv)
        csv_layout.addWidget(csv_info)
        csv_layout.addWidget(btn_csv)
        csv_layout.addStretch()
        top_row.addWidget(csv_box, stretch=1)

        # Split Verification Box
        ver_box = QGroupBox("Strict Flight-Level Split Verification (70 / 15 / 15)")
        ver_layout = QVBoxLayout(ver_box)
        self.lbl_disjoint_badge = QLabel("Pending...")
        self.lbl_disjoint_badge.setFont(QFont("Segoe UI", 10, QFont.Bold))
        self.txt_split_summary = QTextEdit()
        self.txt_split_summary.setReadOnly(True)
        self.txt_split_summary.setMaximumHeight(130)
        ver_layout.addWidget(self.lbl_disjoint_badge)
        ver_layout.addWidget(self.txt_split_summary)
        top_row.addWidget(ver_box, stretch=2)

        layout.addLayout(top_row)

        # Standardization Stats Table
        stats_box = QGroupBox(
            "Training-Only Standardization Statistics (Applied Unchanged to Validation & Test)"
        )
        stats_layout = QVBoxLayout(stats_box)
        self.tbl_stats = QTableWidget(12, 4)
        self.tbl_stats.setHorizontalHeaderLabels(
            ["State Feature", "Train Mean", "Train Std", "Applied Scale (1.0 if Std==0)"]
        )
        self.tbl_stats.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        stats_layout.addWidget(self.tbl_stats)
        layout.addWidget(stats_box, stretch=1)

        self.tabs.addTab(tab, "1. Data & Split Verification")

    # -------------------------------------------------------------------------
    # TAB 2: RUNTIME MLP BUILDER & TRAINER
    # -------------------------------------------------------------------------
    def _build_tab2_trainer(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)

        # Left column: Runtime Architecture Editor + Hyperparameters
        left_col = QVBoxLayout()

        arch_box = QGroupBox("Runtime MLP Architecture Editor (0 to 5 Hidden Layers)")
        arch_layout = QVBoxLayout(arch_box)

        btn_row = QHBoxLayout()
        btn_add_layer = QPushButton("+ Add Hidden Layer")
        btn_add_layer.setObjectName("accentBtn")
        btn_add_layer.clicked.connect(self._add_hidden_layer)

        btn_rem_layer = QPushButton("- Remove Last Layer")
        btn_rem_layer.setObjectName("secondaryBtn")
        btn_rem_layer.clicked.connect(self._remove_hidden_layer)

        btn_row.addWidget(btn_add_layer)
        btn_row.addWidget(btn_rem_layer)
        arch_layout.addLayout(btn_row)

        self.layers_container = QVBoxLayout()
        arch_layout.addLayout(self.layers_container)

        self.lbl_arch_preview = QLabel("Architecture: 12 -> 16 ReLU -> 1")
        self.lbl_arch_preview.setStyleSheet(
            "background: #e3f2fd; padding: 6px; border-radius: 4px; font-weight: 600;"
        )
        arch_layout.addWidget(self.lbl_arch_preview)

        act_row = QHBoxLayout()
        act_row.addWidget(QLabel("Hidden Activation:"))
        self.cmb_activation = QComboBox()
        self.cmb_activation.addItems(["ReLU", "Linear (Identity)"])
        self.cmb_activation.currentTextChanged.connect(self._update_arch_preview)
        act_row.addWidget(self.cmb_activation)
        arch_layout.addLayout(act_row)

        left_col.addWidget(arch_box)

        # Hyperparameters Box
        hp_box = QGroupBox("Training Hyperparameters (Lab Defaults)")
        hp_form = QFormLayout(hp_box)

        self.spn_lr = QDoubleSpinBox()
        self.spn_lr.setDecimals(5)
        self.spn_lr.setRange(0.00001, 0.5)
        self.spn_lr.setSingleStep(0.0005)
        self.spn_lr.setValue(0.001)

        self.spn_wd = QDoubleSpinBox()
        self.spn_wd.setDecimals(6)
        self.spn_wd.setRange(0.0, 0.1)
        self.spn_wd.setSingleStep(0.0001)
        self.spn_wd.setValue(0.0001)

        self.spn_batch = QSpinBox()
        self.spn_batch.setRange(4, 1024)
        self.spn_batch.setValue(64)

        self.spn_epochs = QSpinBox()
        self.spn_epochs.setRange(10, 2000)
        self.spn_epochs.setValue(300)

        self.spn_patience = QSpinBox()
        self.spn_patience.setRange(3, 200)
        self.spn_patience.setValue(20)

        self.spn_train_seed = QSpinBox()
        self.spn_train_seed.setRange(0, 99999)
        self.spn_train_seed.setValue(42)

        hp_form.addRow("Learning Rate (Adam):", self.spn_lr)
        hp_form.addRow("Weight Decay (L2):", self.spn_wd)
        hp_form.addRow("Mini-Batch Size:", self.spn_batch)
        hp_form.addRow("Max Epochs:", self.spn_epochs)
        hp_form.addRow("Early Stopping Patience:", self.spn_patience)
        hp_form.addRow("Initialization Seed:", self.spn_train_seed)
        left_col.addWidget(hp_box)

        layout.addLayout(left_col, stretch=1)

        # Right column: Action Buttons + Live Log
        right_col = QVBoxLayout()

        actions_box = QGroupBox("Experiment Execution")
        act_grid = QGridLayout(actions_box)

        self.btn_train_all = QPushButton("Run Complete Standard Lab Suite (Baselines + MLP 0, 1, 2, 3)")
        self.btn_train_all.setObjectName("accentBtn")
        self.btn_train_all.clicked.connect(self._on_train_all_standard)

        self.btn_train_baselines = QPushButton("Train Linear Baselines (Part a LR + Part b Linear SVM)")
        self.btn_train_baselines.clicked.connect(self._on_train_baselines)

        self.cmb_fe_mode = QComboBox()
        self.cmb_fe_mode.addItems(["|r|", "r^2"])
        self.btn_train_fe = QPushButton("Train Extension: Feature-Engineered LR")
        self.btn_train_fe.setObjectName("secondaryBtn")
        self.btn_train_fe.clicked.connect(self._on_train_fe_lr)

        self.btn_train_lab_mlps = QPushButton("Train Standard Lab MLPs (MLP 0, 1, 2, 3 @ 16 units)")
        self.btn_train_lab_mlps.clicked.connect(self._on_train_lab_mlps)

        self.edt_custom_name = QLineEdit("Custom MLP")
        self.btn_train_custom = QPushButton("Train Custom Runtime MLP")
        self.btn_train_custom.clicked.connect(self._on_train_custom_mlp)

        act_grid.addWidget(self.btn_train_all, 0, 0, 1, 2)
        act_grid.addWidget(self.btn_train_baselines, 1, 0, 1, 2)
        act_grid.addWidget(self.btn_train_lab_mlps, 2, 0, 1, 2)
        act_grid.addWidget(self.cmb_fe_mode, 3, 0)
        act_grid.addWidget(self.btn_train_fe, 3, 1)
        act_grid.addWidget(self.edt_custom_name, 4, 0)
        act_grid.addWidget(self.btn_train_custom, 4, 1)

        right_col.addWidget(actions_box)

        log_box = QGroupBox("Live Training & Evaluation Log")
        log_layout = QVBoxLayout(log_box)
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFont(QFont("Consolas", 9))
        log_layout.addWidget(self.txt_log)
        right_col.addWidget(log_box, stretch=1)

        layout.addLayout(right_col, stretch=1)

        # Initialize with 1 hidden layer of 16 neurons
        self._add_hidden_layer(default_neurons=16)

        self.tabs.addTab(tab, "2. Runtime MLP Builder & Trainer")

    # -------------------------------------------------------------------------
    # TAB 3: MINIMUM ARCHITECTURE FINDER
    # -------------------------------------------------------------------------
    def _build_tab3_min_finder(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        ctrl_box = QGroupBox("Automated Minimum Layers & Perceptrons Search Configuration")
        ctrl_grid = QGridLayout(ctrl_box)

        self.edt_sweep_grid = QLineEdit(
            "[], [1], [2], [3], [4], [6], [8], [16], [2,2], [4,2], [4,4], [8,8], [16,16]"
        )
        self.cmb_target_metric = QComboBox()
        self.cmb_target_metric.addItems(["Val ROC-AUC", "Val F1 (GENTLE TURN)"])

        self.spn_target_thresh = QDoubleSpinBox()
        self.spn_target_thresh.setRange(0.50, 1.00)
        self.spn_target_thresh.setSingleStep(0.01)
        self.spn_target_thresh.setDecimals(3)
        self.spn_target_thresh.setValue(0.950)

        self.btn_run_sweep = QPushButton("Run Minimum Architecture Sweep")
        self.btn_run_sweep.setObjectName("accentBtn")
        self.btn_run_sweep.clicked.connect(self._on_run_sweep)

        ctrl_grid.addWidget(QLabel("Candidate Architectures (comma-separated lists):"), 0, 0)
        ctrl_grid.addWidget(self.edt_sweep_grid, 0, 1, 1, 3)
        ctrl_grid.addWidget(QLabel("Target Validation Metric:"), 1, 0)
        ctrl_grid.addWidget(self.cmb_target_metric, 1, 1)
        ctrl_grid.addWidget(QLabel("Threshold (>="), 1, 2, alignment=Qt.AlignRight)
        ctrl_grid.addWidget(self.spn_target_thresh, 1, 3)
        ctrl_grid.addWidget(self.btn_run_sweep, 2, 0, 1, 4)

        layout.addWidget(ctrl_box)

        # Banner for Minimum Viable Architecture & ReLU Intuition
        self.lbl_min_arch_banner = QLabel(
            "Run the sweep to discover the minimum hidden layers & perceptrons. "
            "Theoretical ReLU intuition: |r| = ReLU(r) + ReLU(-r) requires as few as 1 hidden layer and 2 perceptrons."
        )
        self.lbl_min_arch_banner.setWordWrap(True)
        self.lbl_min_arch_banner.setStyleSheet(
            "background: #e8f5e9; border: 1px solid #66bb6a; padding: 8px; "
            "border-radius: 4px; font-weight: 600; color: #1b5e20;"
        )
        layout.addWidget(self.lbl_min_arch_banner)

        splitter = QSplitter(Qt.Horizontal)

        # Ranked Table
        self.tbl_sweep = QTableWidget(0, 9)
        self.tbl_sweep.setHorizontalHeaderLabels([
            "Arch", "Hidden Layers", "Total Neurons", "Params",
            "Best Epoch", "Val Loss", "Val F1 (Turn)", "Val ROC-AUC", "Meets Target"
        ])
        self.tbl_sweep.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        splitter.addWidget(self.tbl_sweep)

        # Complexity vs Performance Plot
        self.mpl_sweep = MplPanel(figsize=(7, 4.5))
        splitter.addWidget(self.mpl_sweep)
        splitter.setSizes([580, 740])

        layout.addWidget(splitter, stretch=1)
        self.tabs.addTab(tab, "3. Minimum Architecture Finder")

    # -------------------------------------------------------------------------
    # TAB 4: REQUIRED LAB FIGURES & RESULTS TABLE
    # -------------------------------------------------------------------------
    def _build_tab4_figures(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # Top control bar for Figure 5 selector + exports
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Figure 5 MLP Model:"))
        self.cmb_fig5_model = QComboBox()
        self.cmb_fig5_model.currentTextChanged.connect(self._plot_figure5_decision_slice)
        bar.addWidget(self.cmb_fig5_model)

        btn_refresh = QPushButton("Refresh All Figures")
        btn_refresh.setObjectName("secondaryBtn")
        btn_refresh.clicked.connect(self._refresh_all_figures_and_table)
        bar.addWidget(btn_refresh)

        bar.addStretch()

        btn_export_figs = QPushButton("Export All Figures (PNG)")
        btn_export_figs.clicked.connect(self._on_export_figures)
        btn_export_csv = QPushButton("Export Results Table (CSV)")
        btn_export_csv.setObjectName("accentBtn")
        btn_export_csv.clicked.connect(self._on_export_csv)

        bar.addWidget(btn_export_figs)
        bar.addWidget(btn_export_csv)
        layout.addLayout(bar)

        self.fig_tabs = QTabWidget()
        self.mpl_fig1 = MplPanel(figsize=(9, 5))
        self.mpl_fig2 = MplPanel(figsize=(9, 5))
        self.mpl_fig3 = MplPanel(figsize=(10, 5.5))
        self.mpl_fig4 = MplPanel(figsize=(10, 5.5))
        self.mpl_fig5 = MplPanel(figsize=(10, 4.8))

        self.fig_tabs.addTab(self.mpl_fig1, "Fig 1: Learning Curves")
        self.fig_tabs.addTab(self.mpl_fig2, "Fig 2: Val Comparison")
        self.fig_tabs.addTab(self.mpl_fig3, "Fig 3: Test Confusion Matrices")
        self.fig_tabs.addTab(self.mpl_fig4, "Fig 4: Test Metrics")
        self.fig_tabs.addTab(self.mpl_fig5, "Fig 5: 2D (phi, r) Decision Slice")

        # Combined Lab Results Table Tab
        tbl_tab = QWidget()
        tbl_layout = QVBoxLayout(tbl_tab)
        self.tbl_results = QTableWidget(0, 8)
        self.tbl_results.setHorizontalHeaderLabels([
            "Model", "Architecture", "Best Epoch", "Val ROC-AUC",
            "Test Accuracy", "STRAIGHT (P / R / F1)",
            "GENTLE TURN (P / R / F1)", "Test ROC-AUC"
        ])
        self.tbl_results.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        tbl_layout.addWidget(self.tbl_results)
        self.fig_tabs.addTab(tbl_tab, "Combined Lab Results Table")

        layout.addWidget(self.fig_tabs, stretch=1)
        self.tabs.addTab(tab, "4. Lab Figures & Results Table")

    # -------------------------------------------------------------------------
    # TAB 5: LAB REPORT & CONCEPTUAL GUIDE
    # -------------------------------------------------------------------------
    def _build_tab5_report(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        btn_row = QHBoxLayout()
        btn_refresh_rep = QPushButton("Update Data-Backed Report")
        btn_refresh_rep.clicked.connect(self._update_lab_report)
        btn_row.addWidget(btn_refresh_rep)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.txt_report = QTextEdit()
        self.txt_report.setReadOnly(True)
        layout.addWidget(self.txt_report, stretch=1)

        self.tabs.addTab(tab, "5. Lab Report & Conceptual Guide")

    # =========================================================================
    # RUNTIME ARCHITECTURE EDITOR HELPERS
    # =========================================================================

    def _add_hidden_layer(self, checked=False, default_neurons: int = 16):
        if len(self.layer_spinboxes) >= 5:
            QMessageBox.information(self, "Layer Limit", "Maximum of 5 hidden layers reached.")
            return
        idx = len(self.layer_spinboxes) + 1
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 2, 0, 2)

        lbl = QLabel(f"Hidden Layer {idx} Perceptrons:")
        spn = QSpinBox()
        spn.setRange(1, 256)
        spn.setValue(default_neurons if isinstance(default_neurons, int) else 16)
        spn.valueChanged.connect(self._update_arch_preview)

        row_layout.addWidget(lbl)
        row_layout.addWidget(spn)
        self.layers_container.addWidget(row_widget)
        self.layer_spinboxes.append(spn)
        self._update_arch_preview()

    def _remove_hidden_layer(self):
        if not self.layer_spinboxes:
            return
        self.layer_spinboxes.pop()
        item = self.layers_container.takeAt(self.layers_container.count() - 1)
        if item and item.widget():
            item.widget().deleteLater()
        self._update_arch_preview()

    def _get_runtime_hidden_sizes(self) -> List[int]:
        return [spn.value() for spn in self.layer_spinboxes]

    def _get_train_config(self) -> TrainConfig:
        act = "ReLU" if self.cmb_activation.currentText().startswith("ReLU") else "Linear"
        return TrainConfig(
            lr=self.spn_lr.value(),
            weight_decay=self.spn_wd.value(),
            batch_size=self.spn_batch.value(),
            max_epochs=self.spn_epochs.value(),
            patience=self.spn_patience.value(),
            seed=self.spn_train_seed.value(),
            activation=act,
        )

    def _update_arch_preview(self):
        hidden = self._get_runtime_hidden_sizes()
        act = "ReLU" if self.cmb_activation.currentText().startswith("ReLU") else "Linear"
        dummy = QuadcopterMLP(len(STATE_FEATURES), hidden, activation=act)
        params = count_parameters(dummy)
        self.lbl_arch_preview.setText(
            f"Architecture: {format_arch_string(hidden, act)}   |   Trainable Params: {params}"
        )

    # =========================================================================
    # DATA HANDLERS
    # =========================================================================

    def _on_generate_synthetic(self):
        seed = self.spn_data_seed.value()
        noise = self.spn_noise.value()
        spf = self.spn_samples_per_flight.value()
        df = generate_synthetic_flights(
            n_flights=50, samples_per_flight=spf, noise_std=noise, seed=seed
        )
        self.split = prepare_flight_split(
            df, seed=seed, source_desc=f"Synthetic (50 flights, {spf} rows/flight)", noise_std=noise
        )
        self.results.clear()
        self.sweep_results.clear()
        self.min_viable_result = None
        self._populate_tab1_summary()
        self._log(f"[DATA] Generated synthetic dataset: {len(df)} rows across 50 flights (seed={seed}, noise={noise}).")
        self._update_lab_report()

    def _on_load_csv(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Quadcopter Flight CSV", "", "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return
        try:
            df = pd.read_csv(path)
            seed = self.spn_data_seed.value()
            self.split = prepare_flight_split(
                df, seed=seed, source_desc=f"CSV: {os.path.basename(path)}", noise_std=0.0
            )
            self.results.clear()
            self.sweep_results.clear()
            self.min_viable_result = None
            self._populate_tab1_summary()
            self._log(f"[DATA] Loaded {path}: {len(df)} rows across {df['flight_id'].nunique()} flights.")
            self._update_lab_report()
        except Exception as exc:
            QMessageBox.critical(self, "CSV Load Error", str(exc))

    def _populate_tab1_summary(self):
        sp = self.split
        if sp is None:
            return

        if sp.disjoint_ok:
            self.lbl_disjoint_badge.setText("VERIFIED: Train, Validation, and Test flight_id sets are 100% DISJOINT")
            self.lbl_disjoint_badge.setStyleSheet("color: #2e7d32;")
        else:
            self.lbl_disjoint_badge.setText("ERROR: Overlapping flight_id detected!")
            self.lbl_disjoint_badge.setStyleSheet("color: #c62828;")

        summary = (
            f"Source: {sp.source_desc}\n"
            f"Train: {len(sp.train_flights)} flights ({len(sp.y_train)} rows; Turn={int(sp.y_train.sum())}) "
            f"IDs: {sp.train_flights}\n"
            f"Val:   {len(sp.val_flights)} flights ({len(sp.y_val)} rows; Turn={int(sp.y_val.sum())}) "
            f"IDs: {sp.val_flights}\n"
            f"Test:  {len(sp.test_flights)} flights ({len(sp.y_test)} rows; Turn={int(sp.y_test.sum())}) "
            f"IDs: {sp.test_flights}"
        )
        self.txt_split_summary.setPlainText(summary)

        for i, feat in enumerate(STATE_FEATURES):
            self.tbl_stats.setItem(i, 0, QTableWidgetItem(feat))
            self.tbl_stats.setItem(i, 1, QTableWidgetItem(f"{sp.mean[i]:.5f}"))
            self.tbl_stats.setItem(i, 2, QTableWidgetItem(f"{sp.std[i]:.5f}"))
            self.tbl_stats.setItem(i, 3, QTableWidgetItem(f"{sp.scale[i]:.5f}"))

    # =========================================================================
    # TRAINING EXECUTION
    # =========================================================================

    def _set_buttons_enabled(self, enabled: bool):
        for btn in [
            self.btn_train_all,
            self.btn_train_baselines,
            self.btn_train_lab_mlps,
            self.btn_train_fe,
            self.btn_train_custom,
            self.btn_run_sweep,
        ]:
            btn.setEnabled(enabled)

    def _launch_training(self, tasks: List[dict]):
        if self.split is None:
            return
        self._set_buttons_enabled(False)
        cfg = self._get_train_config()
        self.worker = TrainingWorker(tasks, self.split, cfg)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.model_done.connect(self._on_model_done)
        self.worker.finished_all.connect(self._on_training_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    def _on_train_baselines(self):
        tasks = [
            {"kind": "lr", "name": "Logistic Regression (a)"},
            {"kind": "svm", "name": "Linear SVM (b)"},
        ]
        self._launch_training(tasks)

    def _on_train_fe_lr(self):
        mode = self.cmb_fe_mode.currentText()
        tasks = [{"kind": "fe_lr", "name": f"LR + {mode} (Extension)", "mode": mode}]
        self._launch_training(tasks)

    def _on_train_lab_mlps(self):
        tasks = [
            {"kind": "mlp", "name": "MLP 0 (0 hidden)", "category": "lab_mlp", "hidden_sizes": []},
            {"kind": "mlp", "name": "MLP 1 (1 hidden)", "category": "lab_mlp", "hidden_sizes": [16]},
            {"kind": "mlp", "name": "MLP 2 (2 hidden)", "category": "lab_mlp", "hidden_sizes": [16, 16]},
            {"kind": "mlp", "name": "MLP 3 (3 hidden)", "category": "lab_mlp", "hidden_sizes": [16, 16, 16]},
        ]
        self._launch_training(tasks)

    def _on_train_all_standard(self):
        tasks = [
            {"kind": "lr", "name": "Logistic Regression (a)"},
            {"kind": "svm", "name": "Linear SVM (b)"},
            {"kind": "mlp", "name": "MLP 0 (0 hidden)", "category": "lab_mlp", "hidden_sizes": []},
            {"kind": "mlp", "name": "MLP 1 (1 hidden)", "category": "lab_mlp", "hidden_sizes": [16]},
            {"kind": "mlp", "name": "MLP 2 (2 hidden)", "category": "lab_mlp", "hidden_sizes": [16, 16]},
            {"kind": "mlp", "name": "MLP 3 (3 hidden)", "category": "lab_mlp", "hidden_sizes": [16, 16, 16]},
        ]
        self._launch_training(tasks)

    def _on_train_custom_mlp(self):
        hidden = self._get_runtime_hidden_sizes()
        act = "ReLU" if self.cmb_activation.currentText().startswith("ReLU") else "Lin"
        base_name = self.edt_custom_name.text().strip() or "Custom MLP"
        full_name = f"{base_name} ({hidden}, {act})"
        tasks = [{
            "kind": "mlp",
            "name": full_name,
            "category": "custom_mlp",
            "hidden_sizes": hidden,
        }]
        self._launch_training(tasks)

    def _on_worker_progress(self, pct: int, msg: str):
        self.progress_bar.setValue(pct)
        self.status_label.setText(msg)

    def _on_model_done(self, res: ModelResult):
        self.results[res.name] = res
        vm, tm = res.val_metrics, res.test_metrics
        val_loss_str = f"{res.best_val_loss:.4f} (ep {res.best_epoch})" if res.best_val_loss is not None else "N/A"
        self._log(
            f"[DONE] {res.name:<28} | {res.architecture_str:<28} | "
            f"Val Loss: {val_loss_str:<16} | Val AUC: {vm['roc_auc']:.4f} | "
            f"Test Acc: {tm['accuracy']:.4f} | Test AUC: {tm['roc_auc']:.4f}"
        )

    def _on_training_finished(self, msg: str):
        self._set_buttons_enabled(True)
        self.status_label.setText(msg)
        self._refresh_all_figures_and_table()
        self._update_lab_report()

    def _on_worker_error(self, err: str):
        self._set_buttons_enabled(True)
        self._log(f"[ERROR] {err}")
        QMessageBox.critical(self, "Execution Error", err)

    def _log(self, text: str):
        self.txt_log.append(text)

    # =========================================================================
    # MINIMUM ARCHITECTURE SWEEP
    # =========================================================================

    def _parse_sweep_grid(self, text: str) -> List[List[int]]:
        import ast
        raw = f"[{text}]"
        parsed = ast.literal_eval(raw)
        if not isinstance(parsed, list):
            raise ValueError("Grid must be a comma-separated list of integer lists.")
        out: List[List[int]] = []
        for item in parsed:
            if not isinstance(item, list) or not all(isinstance(x, int) and x > 0 for x in item):
                raise ValueError(f"Invalid architecture specification: {item}")
            out.append(item)
        return out

    def _on_run_sweep(self):
        if self.split is None:
            return
        try:
            arch_list = self._parse_sweep_grid(self.edt_sweep_grid.text())
        except Exception as exc:
            QMessageBox.warning(self, "Invalid Search Grid", str(exc))
            return

        self._set_buttons_enabled(False)
        cfg = self._get_train_config()
        self.worker = SweepWorker(arch_list, self.split, cfg)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.finished_sweep.connect(self._on_sweep_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    def _on_sweep_finished(self, sweep_results: List[ModelResult]):
        self._set_buttons_enabled(True)
        self.sweep_results = sweep_results
        metric_key = "roc_auc" if "ROC-AUC" in self.cmb_target_metric.currentText() else "turn_f1"
        thresh = self.spn_target_thresh.value()

        # Identify Minimum Viable Architecture: fewest hidden layers, then fewest neurons, then fewest params
        qualifying = [r for r in sweep_results if r.val_metrics[metric_key] >= thresh]
        if qualifying:
            qualifying.sort(key=lambda r: (len(r.hidden_sizes), sum(r.hidden_sizes), r.num_params))
            self.min_viable_result = qualifying[0]
            # Also register in main results table for comparison
            min_copy = copy.copy(self.min_viable_result)
            min_copy.name = f"Minimal MLP ({min_copy.hidden_sizes})"
            self.results[min_copy.name] = min_copy
        else:
            self.min_viable_result = None

        # Populate sweep table
        self.tbl_sweep.setRowCount(len(sweep_results))
        for row, r in enumerate(sweep_results):
            meets = r.val_metrics[metric_key] >= thresh
            is_min = (self.min_viable_result is not None and r is self.min_viable_result)
            vals = [
                str(r.hidden_sizes),
                str(len(r.hidden_sizes)),
                str(sum(r.hidden_sizes)),
                str(r.num_params),
                str(r.best_epoch),
                f"{r.best_val_loss:.4f}",
                f"{r.val_metrics['turn_f1']:.4f}",
                f"{r.val_metrics['roc_auc']:.4f}",
                "MINIMUM VIABLE" if is_min else ("YES" if meets else "NO"),
            ]
            for col, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if is_min:
                    item.setBackground(QColor("#c8e6c9"))
                    item.setFont(QFont("Segoe UI", 9, QFont.Bold))
                self.tbl_sweep.setItem(row, col, item)

        # Update banner
        if self.min_viable_result is not None:
            mr = self.min_viable_result
            self.lbl_min_arch_banner.setText(
                f"MINIMUM VIABLE ARCHITECTURE FOUND: {mr.hidden_sizes} "
                f"({len(mr.hidden_sizes)} hidden layer(s), {sum(mr.hidden_sizes)} perceptron(s), "
                f"{mr.num_params} params) -> Val Loss={mr.best_val_loss:.4f}, "
                f"Val F1={mr.val_metrics['turn_f1']:.4f}, Val ROC-AUC={mr.val_metrics['roc_auc']:.4f}.\n"
                f"ReLU Intuition: |r| = ReLU(r) + ReLU(-r) allows just 1 hidden layer with 2 neurons "
                f"to isolate both left (-) and right (+) turns around straight flight."
            )
        else:
            self.lbl_min_arch_banner.setText(
                f"No candidate met {self.cmb_target_metric.currentText()} >= {thresh:.3f}. "
                f"Try lowering the threshold, ensuring ReLU activation is selected, or expanding the grid."
            )

        self._plot_sweep_results(thresh, metric_key)
        self._refresh_all_figures_and_table()
        self._update_lab_report()

    def _plot_sweep_results(self, thresh: float, metric_key: str):
        fig = self.mpl_sweep.fig
        fig.clear()
        ax1 = fig.add_subplot(111)
        ax2 = ax1.twinx()

        labels = [str(r.hidden_sizes) for r in self.sweep_results]
        x = np.arange(len(labels))
        val_loss = [r.best_val_loss for r in self.sweep_results]
        val_f1 = [r.val_metrics["turn_f1"] for r in self.sweep_results]
        val_auc = [r.val_metrics["roc_auc"] for r in self.sweep_results]

        l1 = ax1.plot(x, val_auc, "o-", color="#1565c0", linewidth=2, label="Val ROC-AUC")
        l2 = ax1.plot(x, val_f1, "s-", color="#2e7d32", linewidth=2, label="Val F1 (Turn)")
        l3 = ax1.axhline(thresh, color="#6a1b9a", linestyle="--", linewidth=1.3, label=f"Target ({thresh:.2f})")
        l4 = ax2.plot(x, val_loss, "^--", color="#d84315", linewidth=1.6, label="Val BCE Loss")

        if self.min_viable_result is not None:
            min_idx = self.sweep_results.index(self.min_viable_result)
            ax1.axvline(min_idx, color="#2e7d32", alpha=0.25, linewidth=12)
            ax1.annotate(
                f"Min Viable\n{self.min_viable_result.hidden_sizes}",
                xy=(min_idx, val_auc[min_idx]),
                xytext=(min_idx, max(0.25, val_auc[min_idx] - 0.18)),
                arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=1.5),
                fontsize=8,
                fontweight="bold",
                color="#1b5e20",
                ha="center",
            )

        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax1.set_ylabel("Validation ROC-AUC / F1")
        ax1.set_ylim(0.0, 1.05)
        ax2.set_ylabel("Validation BCE Loss", color="#d84315")
        ax1.set_title("Complexity vs. Validation Performance (Minimum Architecture Finder)")
        ax1.grid(True, alpha=0.3)

        lines = l1 + l2 + [l3] + l4
        ax1.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=8)
        fig.tight_layout()
        self.mpl_sweep.canvas.draw()

    # =========================================================================
    # TAB 4: ALL 5 LAB FIGURES & COMBINED RESULTS TABLE
    # =========================================================================

    def _ordered_results(self) -> List[ModelResult]:
        priority = [
            "Logistic Regression (a)",
            "Linear SVM (b)",
            "MLP 0 (0 hidden)",
            "MLP 1 (1 hidden)",
            "MLP 2 (2 hidden)",
            "MLP 3 (3 hidden)",
        ]
        ordered = [self.results[k] for k in priority if k in self.results]
        for k, v in self.results.items():
            if k not in priority:
                ordered.append(v)
        return ordered

    def _refresh_all_figures_and_table(self):
        # Update Fig 5 MLP selector
        mlp_names = [
            r.name for r in self._ordered_results()
            if isinstance(r.model_obj, QuadcopterMLP)
        ]
        current = self.cmb_fig5_model.currentText()
        self.cmb_fig5_model.blockSignals(True)
        self.cmb_fig5_model.clear()
        self.cmb_fig5_model.addItems(mlp_names)
        if current in mlp_names:
            self.cmb_fig5_model.setCurrentText(current)
        elif "MLP 1 (1 hidden)" in mlp_names:
            self.cmb_fig5_model.setCurrentText("MLP 1 (1 hidden)")
        self.cmb_fig5_model.blockSignals(False)

        self._plot_figure1_learning_curves()
        self._plot_figure2_val_comparison()
        self._plot_figure3_confusion_matrices()
        self._plot_figure4_test_metrics()
        self._plot_figure5_decision_slice()
        self._populate_results_table()

    def _plot_figure1_learning_curves(self):
        fig = self.mpl_fig1.fig
        fig.clear()
        mlps = [r for r in self._ordered_results() if r.train_losses]
        if not mlps:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Train MLP models to view Figure 1 (Learning Curves).", ha="center", va="center")
            self.mpl_fig1.canvas.draw()
            return

        cols = min(2, len(mlps))
        rows = int(np.ceil(len(mlps) / cols))
        for idx, r in enumerate(mlps, start=1):
            ax = fig.add_subplot(rows, cols, idx)
            epochs = np.arange(1, len(r.train_losses) + 1)
            ax.plot(epochs, r.train_losses, label="Train BCE", color="#1565c0", linewidth=1.6)
            ax.plot(epochs, r.val_losses, label="Val BCE", color="#d84315", linewidth=1.6)
            ax.axvline(r.best_epoch, color="#2e7d32", linestyle="--", linewidth=1.2,
                       label=f"Best Val (ep {r.best_epoch})")
            ax.scatter([r.best_epoch], [r.best_val_loss], color="#2e7d32", zorder=5, s=30)
            ax.set_title(f"{r.name} [{r.architecture_str}]", fontsize=9)
            ax.set_xlabel("Epoch", fontsize=8)
            ax.set_ylabel("BCE Loss", fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)

        fig.suptitle("Figure 1: MLP Learning Curves (Train & Validation BCE Loss)", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        self.mpl_fig1.canvas.draw()

    def _plot_figure2_val_comparison(self):
        fig = self.mpl_fig2.fig
        fig.clear()
        models = self._ordered_results()
        if not models:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Train models to view Figure 2 (Validation Comparison).", ha="center", va="center")
            self.mpl_fig2.canvas.draw()
            return

        ax = fig.add_subplot(111)
        names = [m.name for m in models]
        x = np.arange(len(names))
        w = 0.25

        accs = [m.val_metrics["accuracy"] for m in models]
        f1s = [m.val_metrics["turn_f1"] for m in models]
        aucs = [m.val_metrics["roc_auc"] for m in models]

        ax.bar(x - w, accs, w, label="Val Accuracy", color="#42a5f5")
        ax.bar(x, f1s, w, label="Val F1 (GENTLE TURN)", color="#66bb6a")
        ax.bar(x + w, aucs, w, label="Val ROC-AUC", color="#ffa726")

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("Figure 2: Validation Metrics Comparison (Model Selection Basis)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        self.mpl_fig2.canvas.draw()

    def _plot_figure3_confusion_matrices(self):
        fig = self.mpl_fig3.fig
        fig.clear()
        models = self._ordered_results()
        if not models:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Train models to view Figure 3 (Test Confusion Matrices).", ha="center", va="center")
            self.mpl_fig3.canvas.draw()
            return

        cols = min(3, len(models))
        rows = int(np.ceil(len(models) / cols))
        for idx, m in enumerate(models, start=1):
            ax = fig.add_subplot(rows, cols, idx)
            cm = m.test_metrics["cm"]
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title(m.name, fontsize=9)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred 0\n(STR)", "Pred 1\n(TURN)"], fontsize=7)
            ax.set_yticklabels(["True 0\n(STR)", "True 1\n(TURN)"], fontsize=7)

            thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontweight="bold", fontsize=10,
                    )

        fig.suptitle(
            "Figure 3: Test Confusion Matrices (Rows = True, Cols = Predicted; GENTLE TURN = 1)",
            fontsize=11, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        self.mpl_fig3.canvas.draw()

    def _plot_figure4_test_metrics(self):
        fig = self.mpl_fig4.fig
        fig.clear()
        models = self._ordered_results()
        if not models:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Train models to view Figure 4 (Test Metrics).", ha="center", va="center")
            self.mpl_fig4.canvas.draw()
            return

        ax = fig.add_subplot(111)
        names = [m.name for m in models]
        x = np.arange(len(names))
        w = 0.18

        acc = [m.test_metrics["accuracy"] for m in models]
        f1_0 = [m.test_metrics["straight_f1"] for m in models]
        f1_1 = [m.test_metrics["turn_f1"] for m in models]
        auc = [m.test_metrics["roc_auc"] for m in models]

        ax.bar(x - 1.5 * w, acc, w, label="Test Accuracy", color="#1e88e5")
        ax.bar(x - 0.5 * w, f1_0, w, label="STRAIGHT F1 (0)", color="#26a69a")
        ax.bar(x + 0.5 * w, f1_1, w, label="GENTLE TURN F1 (1)", color="#ef5350")
        ax.bar(x + 1.5 * w, auc, w, label="Test ROC-AUC", color="#ab47bc")

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=22, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title("Figure 4: Held-Out Test Performance (Accuracy, Class-Wise F1, ROC-AUC)")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        self.mpl_fig4.canvas.draw()

    def _plot_figure5_decision_slice(self):
        fig = self.mpl_fig5.fig
        fig.clear()
        if self.split is None:
            return

        selected_mlp = self.cmb_fig5_model.currentText()
        candidates = []
        if "Logistic Regression (a)" in self.results:
            candidates.append(self.results["Logistic Regression (a)"])
        if "Linear SVM (b)" in self.results:
            candidates.append(self.results["Linear SVM (b)"])
        if selected_mlp in self.results:
            candidates.append(self.results[selected_mlp])

        if not candidates:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, "Train baselines and an MLP to view Figure 5 (2D Decision Slice).", ha="center", va="center")
            self.mpl_fig5.canvas.draw()
            return

        phi_idx = STATE_FEATURES.index("phi")
        r_idx = STATE_FEATURES.index("r")

        # Build 2D grid in standardized space (other 10 features held at 0.0 = training mean)
        phi_std_vals = np.linspace(-3.0, 3.0, 100)
        r_std_vals = np.linspace(-3.0, 3.0, 100)
        PP, RR = np.meshgrid(phi_std_vals, r_std_vals)
        grid = np.zeros((PP.size, len(STATE_FEATURES)), dtype=np.float32)
        grid[:, phi_idx] = PP.ravel()
        grid[:, r_idx] = RR.ravel()

        # Physical axes labels for interpretability
        phi_phys = PP * self.split.scale[phi_idx] + self.split.mean[phi_idx]
        r_phys = RR * self.split.scale[r_idx] + self.split.mean[r_idx]

        # Test scatter points
        te_phi = self.split.X_test_raw[:, phi_idx]
        te_r = self.split.X_test_raw[:, r_idx]
        te_y = self.split.y_test

        for idx, res in enumerate(candidates, start=1):
            ax = fig.add_subplot(1, len(candidates), idx)
            probs = predict_on_standardized_grid(res, grid, self.split).reshape(PP.shape)
            cf = ax.contourf(phi_phys, r_phys, probs, levels=np.linspace(0, 1, 15), cmap="RdBu_r", alpha=0.75)
            ax.contour(phi_phys, r_phys, probs, levels=[0.5], colors="black", linewidths=1.5)

            ax.scatter(
                te_phi[te_y == 0], te_r[te_y == 0], c="#1565c0", s=10, alpha=0.55,
                edgecolors="none", label="Test STRAIGHT (0)"
            )
            ax.scatter(
                te_phi[te_y == 1], te_r[te_y == 1], c="#c62828", s=10, alpha=0.55,
                edgecolors="none", label="Test TURN (1)"
            )
            ax.set_title(res.name, fontsize=9)
            ax.set_xlabel("Roll angle, phi (rad)", fontsize=8)
            if idx == 1:
                ax.set_ylabel("Yaw rate, r (rad/s)", fontsize=8)
            ax.legend(fontsize=7, loc="upper right")
            fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04, label="P(TURN)")

        fig.suptitle(
            "Figure 5: 2D Decision-Region Slice in (phi, r) — Other 10 Standardized Features Held at 0",
            fontsize=10, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        self.mpl_fig5.canvas.draw()

    def _populate_results_table(self):
        models = self._ordered_results()
        self.tbl_results.setRowCount(len(models))
        for row, m in enumerate(models):
            vm, tm = m.val_metrics, m.test_metrics
            str_prf = f"{tm['straight_p']:.3f} / {tm['straight_r']:.3f} / {tm['straight_f1']:.3f}"
            trn_prf = f"{tm['turn_p']:.3f} / {tm['turn_r']:.3f} / {tm['turn_f1']:.3f}"
            vals = [
                m.name,
                m.architecture_str,
                str(m.best_epoch) if m.best_epoch else "-",
                f"{vm['roc_auc']:.4f}",
                f"{tm['accuracy']:.4f}",
                str_prf,
                trn_prf,
                f"{tm['roc_auc']:.4f}",
            ]
            for col, val in enumerate(vals):
                self.tbl_results.setItem(row, col, QTableWidgetItem(val))

    # =========================================================================
    # EXPORT HANDLERS
    # =========================================================================

    def _on_export_figures(self):
        out_dir = QFileDialog.getExistingDirectory(self, "Select Folder to Save Lab Figures (PNG)")
        if not out_dir:
            return
        figs = [
            ("Figure1_Learning_Curves.png", self.mpl_fig1.fig),
            ("Figure2_Validation_Comparison.png", self.mpl_fig2.fig),
            ("Figure3_Test_Confusion_Matrices.png", self.mpl_fig3.fig),
            ("Figure4_Test_Metrics.png", self.mpl_fig4.fig),
            ("Figure5_Decision_Region_Slice.png", self.mpl_fig5.fig),
            ("Minimum_Architecture_Sweep.png", self.mpl_sweep.fig),
        ]
        for fname, fig in figs:
            fig.savefig(os.path.join(out_dir, fname), dpi=200, bbox_inches="tight")
        QMessageBox.information(self, "Export Complete", f"Saved 6 PNG figures to:\n{out_dir}")

    def _on_export_csv(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Results Table as CSV", "quadcopter_mlp_results.csv", "CSV Files (*.csv)"
        )
        if not path:
            return
        rows = []
        for m in self._ordered_results():
            vm, tm = m.val_metrics, m.test_metrics
            rows.append({
                "Model": m.name,
                "Architecture": m.architecture_str,
                "Activation": m.activation,
                "Params": m.num_params,
                "Best_Epoch": m.best_epoch,
                "Best_Val_Loss": m.best_val_loss,
                "Val_Accuracy": vm["accuracy"],
                "Val_Turn_F1": vm["turn_f1"],
                "Val_ROC_AUC": vm["roc_auc"],
                "Test_Accuracy": tm["accuracy"],
                "STRAIGHT_Precision": tm["straight_p"],
                "STRAIGHT_Recall": tm["straight_r"],
                "STRAIGHT_F1": tm["straight_f1"],
                "GENTLE_TURN_Precision": tm["turn_p"],
                "GENTLE_TURN_Recall": tm["turn_r"],
                "GENTLE_TURN_F1": tm["turn_f1"],
                "Test_ROC_AUC": tm["roc_auc"],
            })
        pd.DataFrame(rows).to_csv(path, index=False)
        QMessageBox.information(self, "Export Complete", f"Results table saved to:\n{path}")

    # =========================================================================
    # TAB 5: DATA-BACKED LAB REPORT & CONCEPTUAL GUIDE
    # =========================================================================

    def _update_lab_report(self):
        sp = self.split
        cfg = self._get_train_config()
        if sp is None:
            return

        lr_res = self.results.get("Logistic Regression (a)")
        svm_res = self.results.get("Linear SVM (b)")
        mlp0 = self.results.get("MLP 0 (0 hidden)")
        mlp1 = self.results.get("MLP 1 (1 hidden)")
        mlp2 = self.results.get("MLP 2 (2 hidden)")

        def fmt(res, split_key="test_metrics"):
            if res is None:
                return "Not trained yet"
            m = getattr(res, split_key)
            return f"Acc={m['accuracy']:.4f}, Turn-F1={m['turn_f1']:.4f}, ROC-AUC={m['roc_auc']:.4f}"

        min_text = (
            f"{self.min_viable_result.hidden_sizes} ({self.min_viable_result.num_params} params, "
            f"Val ROC-AUC={self.min_viable_result.val_metrics['roc_auc']:.4f})"
            if self.min_viable_result
            else "Sweep not run yet"
        )

        html = f"""
        <h2>UET Lahore Intelligent Systems Lab — Part (c) Experiment Report</h2>
        <h3>1. Experimental Setup & Disjoint Split Proof</h3>
        <ul>
            <li><b>Dataset Source:</b> {sp.source_desc} (Noise std={sp.noise_std}, Seed={sp.seed})</li>
            <li><b>Input Features (12):</b> {', '.join(STATE_FEATURES)} (Excluded: flight_id, time)</li>
            <li><b>Flight-Level Split:</b> {len(sp.train_flights)} Train / {len(sp.val_flights)} Val / {len(sp.test_flights)} Test flights —
                <b>Disjoint Check: {'PASS (100% Disjoint)' if sp.disjoint_ok else 'FAIL'}</b></li>
            <li><b>Preprocessing:</b> Training-only standardization applied unchanged to Val and Test (scale=1.0 if std==0).</li>
            <li><b>MLP Hyperparameters:</b> Adam (lr={cfg.lr}, weight_decay={cfg.weight_decay}),
                BCEWithLogitsLoss, Batch={cfg.batch_size}, Max Epochs={cfg.max_epochs},
                Early Stopping Patience={cfg.patience}, Activation={cfg.activation}, Seed={cfg.seed}.</li>
            <li><b>Minimum Viable Architecture Found:</b> {min_text}</li>
        </ul>

        <h3>2. Live Quantitative Summary</h3>
        <ul>
            <li><b>Part (a) Logistic Regression:</b> Val [{fmt(lr_res, 'val_metrics')}] | Test [{fmt(lr_res)}]</li>
            <li><b>Part (b) Linear SVM:</b> Val [{fmt(svm_res, 'val_metrics')}] | Test [{fmt(svm_res)}]</li>
            <li><b>MLP 0 (Control, 0 hidden):</b> Val [{fmt(mlp0, 'val_metrics')}] | Test [{fmt(mlp0)}]</li>
            <li><b>MLP 1 (1 hidden, 16 units):</b> Val [{fmt(mlp1, 'val_metrics')}] | Test [{fmt(mlp1)}]</li>
            <li><b>MLP 2 (2 hidden, 16-16 units):</b> Val [{fmt(mlp2, 'val_metrics')}] | Test [{fmt(mlp2)}]</li>
        </ul>

        <h3>3. Conceptual Lab Questions & Data-Backed Analysis</h3>
        <ol>
            <li><b>Logistic Regression vs. Linear SVM Objectives & Shared Limitation:</b>
                Logistic regression minimizes binary cross-entropy to estimate calibrated probabilities, whereas a linear SVM maximizes the classification margin using hinge loss. Despite different objectives, both compute a single linear score <i>w<sup>T</sup>x + b</i>, so neither can form a curved or disconnected decision boundary.</li>
            <li><b>Why Both Linear Models Struggle on (phi, r):</b>
                STRAIGHT flight clusters around (phi, r) ≈ (0, 0), while GENTLE TURN occupies <i>two</i> separated regions (positive and negative roll/yaw-rate). A single hyperplane cannot isolate both turn regions simultaneously without slicing through the straight region.</li>
            <li><b>Role of ReLU & The |r| Intuition:</b>
                ReLU(a) = max(0, a) bends the input-output mapping. Two hidden ReLU neurons can directly synthesize a turning-magnitude detector: <b>|r| = ReLU(r) + ReLU(-r)</b>. If ReLU is switched to <i>Linear (Identity)</i> in Tab 2, stacking multiple layers collapses algebraically into one linear matrix multiplication and fails just like logistic regression.</li>
            <li><b>MLP 0 Control Check:</b>
                MLP 0 (12 → 1 logit) has no hidden layer and belongs to the exact same linear hypothesis class as Part (a) Logistic Regression; minor metric differences arise only from Adam optimization, L2 weight decay, and early stopping.</li>
            <li><b>Depth, Underfitting & Overfitting:</b>
                Because the underlying flight-mode boundary is primarily a symmetric magnitude threshold in (phi, r), a single hidden layer (MLP 1—or even the minimal 1-hidden-layer network from Tab 3) already captures the nonlinear separation. Adding 2 or 3 hidden layers increases trainable parameters and can cause validation loss to plateau or rise while training loss continues dropping (overfitting).</li>
            <li><b>Why Same Flight-Level Split & Validation Selection Matter:</b>
                Keeping identical disjoint flights across all models prevents data leakage from temporally correlated snapshots of the same flight and ensures fair comparison. Selecting architecture/epochs via validation loss avoids overfitting to the held-out test set.</li>
            <li><b>Temporal Information & Sequence Extension:</b>
                This MLP classifies a single instantaneous 12-variable snapshot without memory of earlier states. To exploit temporal dynamics (e.g., turn entry/exit transients), the pipeline would need sliding time-windowed inputs (flattened or 1D-CNN) or sequence models such as RNNs/LSTMs/GRUs trained on contiguous flight subsequences.</li>
        </ol>
        """
        self.txt_report.setHtml(html)


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = QuadcopterMLPLabApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()