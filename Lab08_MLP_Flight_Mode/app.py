#!/usr/bin/env python3
"""
Intelligent Systems Lab - Part (c): MLP Classification for Quadcopter Flight-Mode Recognition
BS Mechatronics & Control Engineering, UET Lahore

Single-file PyQt5 + PyTorch + scikit-learn + Matplotlib application.

Run:   python app.py
"""
import copy
import math
import os
import sys
import traceback
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import (FigureCanvasQTAgg as FigureCanvas,
                                                NavigationToolbar2QT)

import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, confusion_matrix, log_loss,
                             precision_recall_fscore_support, roc_auc_score)

from PyQt5 import QtCore, QtGui, QtWidgets

warnings.filterwarnings("ignore")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

# =============================================================================
# 0. Constants
# =============================================================================
FEATURES = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
IDX_PHI, IDX_R = FEATURES.index("phi"), FEATURES.index("r")
CLASS_NAMES = ["STRAIGHT", "GENTLE TURN"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
          "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#393b79", "#637939"]

N_LR, N_SVM, N_FE = "Logistic Regression (a)", "Linear SVM (b)", "LR + |r| (extension)"
FIXED_ORDER = [N_LR, N_SVM, "MLP 0", "MLP 1", "MLP 2", "MLP 3", N_FE]

METRIC_KEYS = ["acc", "p0", "r0", "f0", "p1", "r1", "f1", "auc"]
METRIC_LABELS = ["Accuracy", "STRAIGHT\nprecision", "STRAIGHT\nrecall", "STRAIGHT\nF1",
                 "TURN\nprecision", "TURN\nrecall", "TURN\nF1", "ROC-AUC"]


# =============================================================================
# 1. Data: synthetic generator, loader, flight-level split, standardisation
# =============================================================================
def generate_synthetic(n_flights=50, n_steps=300, noise=1.0, seed=42, dt=0.1):
    """Synthetic quadcopter flights.

    STRAIGHT rows sit near (phi, r) = (0, 0); GENTLE TURN rows have |r| large with
    either sign (left/right turns share label 1) and phi of matching sign.
    Each flight = 10 segments of 30 steps (straight / left / right).
    """
    rng = np.random.default_rng(seed)
    sig = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.03, 0.02, 0.01, 0.01, 0.02, 0.01, 0.008]) * noise
    seg_len = 30
    n_seg = max(2, n_steps // seg_len)
    rows = []
    for fid in range(1, n_flights + 1):
        v = rng.uniform(3, 8)
        x, y, z = rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(5, 20)
        psi = rng.uniform(-np.pi, np.pi)
        phi = theta = r = 0.0
        modes = rng.choice([0, 1, -1], size=n_seg, p=[0.45, 0.275, 0.275])
        modes[0] = 0                          # guarantee both classes in each flight
        modes[1] = rng.choice([1, -1])
        t = 0
        for m in modes:
            if m == 0:
                phi_c, r_c = rng.normal(0, 0.05), 0.0
            else:
                phi_c, r_c = m * rng.uniform(0.15, 0.6), m * rng.uniform(0.08, 0.2)
            for _ in range(seg_len):
                phi_old, th_old = phi, theta
                phi += 0.35 * (phi_c - phi) + rng.normal(0, 0.02)
                r += 0.35 * (r_c - r) + rng.normal(0, 0.004)
                theta += 0.2 * (0 - theta) + rng.normal(0, 0.02)
                psi += r * dt
                vx, vy, vz = v * np.cos(psi), v * np.sin(psi), rng.normal(0, 0.1)
                x += vx * dt; y += vy * dt; z += vz * dt
                p, q = (phi - phi_old) / dt, (theta - th_old) / dt
                psi_w = (psi + np.pi) % (2 * np.pi) - np.pi
                state = np.array([x, y, z, vx, vy, vz, phi, theta, psi_w, p, q, r])
                state = state + rng.normal(0, 1, 12) * sig        # measurement noise
                rows.append([fid, round(t * dt, 3), *state, int(m != 0)])
                t += 1
    return pd.DataFrame(rows, columns=["flight_id", "time", *FEATURES, "label"])


class DataBundle:
    """Holds the dataset, the strict flight-level split and train-only standardisation."""

    def __init__(self, df, seed, source):
        need = ["flight_id", *FEATURES, "label"]
        miss = [c for c in need if c not in df.columns]
        if miss:
            raise ValueError(f"CSV is missing columns: {miss}")
        df = df.dropna(subset=need).copy()
        df["label"] = df["label"].astype(int)
        if not set(df["label"].unique()) <= {0, 1}:
            raise ValueError("label must contain only 0 (STRAIGHT) and 1 (GENTLE TURN)")
        self.df, self.seed, self.source = df, seed, source

        ids = sorted(df["flight_id"].unique().tolist())
        n = len(ids)
        if n < 10:
            raise ValueError("Need at least 10 flights for a 70/15/15 flight-level split")
        perm = np.random.default_rng(seed).permutation(len(ids))
        ids = [ids[i] for i in perm]
        ntr, nva = int(round(0.70 * n)), int(0.15 * n)        # 50 flights -> 35 / 7 / 8
        self.ids = {"train": sorted(ids[:ntr]), "val": sorted(ids[ntr:ntr + nva]),
                    "test": sorted(ids[ntr + nva:])}
        self.raw, self.y = {}, {}
        for k, fl in self.ids.items():
            m = df["flight_id"].isin(fl)
            self.raw[k] = df.loc[m, FEATURES].to_numpy(float)       # flight_id/time never used
            self.y[k] = df.loc[m, "label"].to_numpy(int)
        if len(set(self.y["train"])) < 2:
            raise ValueError("Training split contains a single class only")

        # standardisation: TRAIN rows only
        self.mean = self.raw["train"].mean(0)
        self.std = self.raw["train"].std(0)
        self.scale = np.where(self.std == 0, 1.0, self.std)
        self.X = {k: (v - self.mean) / self.scale for k, v in self.raw.items()}

        s = {k: set(v) for k, v in self.ids.items()}
        self.inter = {"train∩val": s["train"] & s["val"], "train∩test": s["train"] & s["test"],
                      "val∩test": s["val"] & s["test"]}
        self.disjoint = all(len(v) == 0 for v in self.inter.values())
        self.all_covered = sum(len(v) for v in self.ids.values()) == n


def load_csv(path, seed):
    df = pd.read_csv(path)
    return DataBundle(df, seed, f"CSV file: {path}")


# =============================================================================
# 2. Metrics & result container
# =============================================================================
def compute_metrics(y, score, pred, loss=np.nan):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    try:
        auc = roc_auc_score(y, score)
    except ValueError:
        auc = float("nan")
    return dict(acc=accuracy_score(y, pred), p0=p[0], r0=r[0], f0=f[0], p1=p[1], r1=r[1],
                f1=f[1], auc=auc, loss=loss, cm=confusion_matrix(y, pred, labels=[0, 1]))


class ModelResult:
    def __init__(self, **kw):
        self.name, self.kind, self.hidden, self.activation = "", "mlp", None, "ReLU"
        self.arch, self.n_params, self.best_epoch, self.epochs_run = "", 0, None, None
        self.hist_train, self.hist_val, self.hp = [], [], {}
        self.val, self.test = {}, {}
        self.score_fn = None   # standardised 12-d X -> raw score used for AUC
        self.viz_fn = None     # standardised 12-d X -> probability-like value in [0, 1]
        self.__dict__.update(kw)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def arch_str(hidden, act="ReLU"):
    a = "ReLU" if act == "ReLU" else "Linear"
    return "12→" + "".join(f"{h} {a}→" for h in hidden) + "1"


def finish_result(res, data, score_fn, thr, is_prob, val_loss=None):
    """Evaluate on val and test with the standard rule (prob>=0.5 / score>=0)."""
    res.score_fn = score_fn
    for split in ("val", "test"):
        X, y = data.X[split], data.y[split]
        s = score_fn(X)
        loss = np.nan
        if is_prob:
            loss = log_loss(y, np.clip(s, 1e-7, 1 - 1e-7), labels=[0, 1])
        setattr(res, split, compute_metrics(y, s, (s >= thr).astype(int), loss))
    if val_loss is not None:
        res.val["loss"] = val_loss
    return res


# =============================================================================
# 3. Models: sklearn baselines + PyTorch MLP
# =============================================================================
def train_logreg(data):
    clf = LogisticRegression(max_iter=3000)
    clf.fit(data.X["train"], data.y["train"])
    f = lambda X: clf.predict_proba(X)[:, 1]
    res = ModelResult(name=N_LR, kind="linear", arch="12→1 (sigmoid)", n_params=13,
                      hp={"model": "LogisticRegression (L2, C=1)"})
    res.viz_fn = f
    return finish_result(res, data, f, 0.5, True)


def train_svm(data, seed):
    clf = LinearSVC(C=1.0, loss="hinge", dual=True, max_iter=50000, random_state=seed)
    clf.fit(data.X["train"], data.y["train"])
    f = lambda X: clf.decision_function(X)
    res = ModelResult(name=N_SVM, kind="linear", arch="12→1 (score w·x+b)", n_params=13,
                      hp={"model": "LinearSVC (hinge, C=1)", "seed": seed})
    res.viz_fn = lambda X: sigmoid(clf.decision_function(X))
    return finish_result(res, data, f, 0.0, False)


def train_fe_logreg(data):
    """Logistic regression with the engineered feature |r| (optional extension)."""
    r_tr = np.abs(data.raw["train"][:, IDX_R])
    m, s = r_tr.mean(), (r_tr.std() or 1.0)

    def aug(X):
        raw_r = X[:, IDX_R] * data.scale[IDX_R] + data.mean[IDX_R]
        return np.hstack([X, ((np.abs(raw_r) - m) / s)[:, None]])

    clf = LogisticRegression(max_iter=3000)
    clf.fit(aug(data.X["train"]), data.y["train"])
    f = lambda X: clf.predict_proba(aug(X))[:, 1]
    res = ModelResult(name=N_FE, kind="linear", arch="12+|r|→1 (sigmoid)", n_params=14,
                      hp={"model": "LogisticRegression + |r| feature"})
    res.viz_fn = f
    return finish_result(res, data, f, 0.5, True)


def build_mlp(hidden, activation, in_dim=12):
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU() if activation == "ReLU" else nn.Identity()]
        d = h
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def train_mlp(data, name, hidden, hp, cb=None, stop=None):
    """Fresh-initialised MLP; Adam + BCEWithLogits; early stopping on val loss; best ckpt restored."""
    seed = hp["seed"]
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build_mlp(hidden, hp["act"])
    Xtr = torch.tensor(data.X["train"], dtype=torch.float32)
    ytr = torch.tensor(data.y["train"], dtype=torch.float32)
    Xva = torch.tensor(data.X["val"], dtype=torch.float32)
    yva = torch.tensor(data.y["val"], dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    lossf = nn.BCEWithLogitsLoss()
    n = len(Xtr)
    bs = min(hp["bs"], n)
    best, best_state, best_ep, wait = float("inf"), None, 0, 0
    ht, hv = [], []
    for ep in range(1, hp["epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            lossf(model(Xtr[idx]).squeeze(1), ytr[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tl = lossf(model(Xtr).squeeze(1), ytr).item()
            vl = lossf(model(Xva).squeeze(1), yva).item()
        ht.append(tl); hv.append(vl)
        if vl < best:
            best, best_ep, wait = vl, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if cb:
            cb(ep, hp["epochs"], tl, vl)
        if wait >= hp["patience"] or (stop and stop()):
            break
    model.load_state_dict(best_state)
    model.eval()

    def f(X):
        with torch.no_grad():
            return torch.sigmoid(model(torch.as_tensor(X, dtype=torch.float32))).numpy().ravel()

    res = ModelResult(name=name, kind="mlp", hidden=list(hidden), activation=hp["act"],
                      arch=arch_str(hidden, hp["act"]),
                      n_params=sum(p.numel() for p in model.parameters()),
                      best_epoch=best_ep, epochs_run=len(ht), hist_train=ht, hist_val=hv,
                      hp=dict(hp))
    res.viz_fn = f
    return finish_result(res, data, f, 0.5, True, val_loss=best)


# =============================================================================
# 4. Background worker
# =============================================================================
class Worker(QtCore.QThread):
    progress = QtCore.pyqtSignal(int, str)
    log = QtCore.pyqtSignal(str)
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.stop_requested = False

    def run(self):
        try:
            self.done.emit(self.fn(self))
        except Exception:
            self.failed.emit(traceback.format_exc())


def run_tasks(worker, tasks):
    """tasks = [(label, fn(cb, stop) -> ModelResult)]"""
    out, n = [], len(tasks)
    for i, (label, fn) in enumerate(tasks):
        if worker.stop_requested:
            worker.log.emit("Stopped by user.")
            break
        worker.progress.emit(int(100 * i / n), f"{label} ...")

        def cb(ep, mx, tl, vl, i=i, label=label):
            if ep == 1 or ep % 5 == 0:
                worker.progress.emit(int(100 * (i + ep / mx) / n),
                                     f"{label}: epoch {ep}/{mx}  train={tl:.4f}  val={vl:.4f}")

        res = fn(cb, lambda: worker.stop_requested)
        out.append(res)
        extra = f", best epoch {res.best_epoch}/{res.epochs_run}" if res.best_epoch else ""
        worker.log.emit(f"✔ {res.name} {res.arch}: val AUC={res.val['auc']:.4f}, "
                        f"val F1={res.val['f1']:.4f}, test acc={res.test['acc']:.4f}{extra}")
    worker.progress.emit(100, "Done")
    return out


def baseline_tasks(data, seed):
    return [("Logistic Regression", lambda cb, st: train_logreg(data)),
            ("Linear SVM", lambda cb, st: train_svm(data, seed)),
            ("LR + |r|", lambda cb, st: train_fe_logreg(data))]


def mlp_task(data, name, hidden, hp):
    return (name, lambda cb, st: train_mlp(data, name, hidden, hp, cb, st))


def act_suffix(hp):
    return "" if hp["act"] == "ReLU" else " (Linear act.)"


def parse_arch_list(text):
    """'2-2, 4-2' -> [[2,2],[4,2]];  '1,2,3' -> [[1],[2],[3]]"""
    out = []
    for item in text.replace(";", ",").split(","):
        item = item.strip().lower().replace("x", "-")
        if not item:
            continue
        h = [int(t) for t in item.split("-") if t.strip()]
        if not h or min(h) < 1 or max(h) > 512:
            raise ValueError(f"Bad architecture '{item}' (sizes must be 1..512)")
        out.append(h)
    return out


def pick_minimal(cands, crit, thr):
    ok = [c for c in cands if c.val[crit] >= thr]
    if not ok:
        return None
    return min(ok, key=lambda c: (len(c.hidden), sum(c.hidden), c.n_params))


# =============================================================================
# 5. Figures (stateless drawing functions: usable for display and PNG export)
# =============================================================================
def _msg(fig, text):
    fig.clear()
    fig.text(0.5, 0.5, text, ha="center", va="center", fontsize=12, color="#666")


def _color(i):
    return COLORS[i % len(COLORS)]


def draw_fig1(fig, results, data=None, extra=None):
    fig.clear()
    ms = [r for r in results if r.hist_train]
    if not ms:
        return _msg(fig, "Figure 1: train at least one MLP first")
    cols = min(3, len(ms)); rows = math.ceil(len(ms) / cols)
    for i, r in enumerate(ms):
        ax = fig.add_subplot(rows, cols, i + 1)
        ep = np.arange(1, len(r.hist_train) + 1)
        ax.plot(ep, r.hist_train, label="Train BCE")
        ax.plot(ep, r.hist_val, label="Validation BCE")
        be = r.best_epoch
        ax.axvline(be, ls="--", c="k", lw=0.8)
        ax.plot(be, r.hist_val[be - 1], "r*", ms=12, label=f"Best val-loss epoch = {be}")
        ax.set_title(f"{r.name}\n{r.arch}", fontsize=9)
        ax.set_xlabel("Epoch"); ax.set_ylabel("BCE loss"); ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    fig.suptitle("Figure 1 - MLP learning curves", fontsize=11)


def _grouped(ax, models, keys, labels, getter):
    n = len(models); w = 0.82 / n; x = np.arange(len(keys))
    for i, m in enumerate(models):
        vals = [getter(m, k) for k in keys]
        bars = ax.bar(x - 0.41 + w * (i + 0.5), vals, w, label=m.name, color=_color(i))
        if n * len(keys) <= 48:
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.2f}", ha="center",
                            va="bottom", fontsize=6, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.12); ax.grid(axis="y", alpha=.3)
    ax.legend(fontsize=7, ncol=2, loc="lower right")


def draw_fig2(fig, results, data=None, extra=None):
    fig.clear()
    if not results:
        return _msg(fig, "Figure 2: train models first")
    ax = fig.add_subplot(111)
    _grouped(ax, results, ["acc", "f1", "auc"], ["Accuracy", "F1 (GENTLE TURN)", "ROC-AUC"],
             lambda m, k: m.val[k])
    ax.set_title("Figure 2 - Validation comparison (use validation, not test, to select the MLP depth)")


def draw_fig3(fig, results, data=None, extra=None):
    fig.clear()
    if not results:
        return _msg(fig, "Figure 3: train models first")
    cols = min(4, len(results)); rows = math.ceil(len(results) / cols)
    for i, r in enumerate(results):
        ax = fig.add_subplot(rows, cols, i + 1)
        cm = r.test["cm"]
        ax.imshow(cm, cmap="Blues")
        for a in range(2):
            for b in range(2):
                ax.text(b, a, str(cm[a, b]), ha="center", va="center", fontsize=11,
                        color="white" if cm[a, b] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["STRAIGHT\n(0)", "TURN\n(1)"], fontsize=7)
        ax.set_yticklabels(["STRAIGHT (0)", "TURN (1)"], fontsize=7, rotation=90, va="center")
        ax.set_xlabel("Predicted", fontsize=8); ax.set_ylabel("True", fontsize=8)
        ax.set_title(f"{r.name}\nacc={r.test['acc']:.3f}", fontsize=8)
    fig.suptitle("Figure 3 - Test confusion matrices (rows = true, columns = predicted; GENTLE TURN = 1)",
                 fontsize=10)


def draw_fig4(fig, results, data=None, extra=None):
    fig.clear()
    if not results:
        return _msg(fig, "Figure 4: train models first")
    ax = fig.add_subplot(111)
    _grouped(ax, results, METRIC_KEYS, METRIC_LABELS, lambda m, k: m.test[k])
    ax.set_title("Figure 4 - Test metrics (prob ≥ 0.5 for LR/MLP, decision score ≥ 0 for linear SVM)")


def draw_fig5(fig, results, data, name):
    fig.clear()
    if data is None:
        return _msg(fig, "No data")
    by = {r.name: r for r in results}
    panels = [by.get(N_LR), by.get(N_SVM), by.get(name)]
    titles = ["Logistic regression (a)", "Linear SVM (b)  [σ(score)]", f"{name}"]
    phi_r, r_r = data.raw["train"][:, IDX_PHI], data.raw["train"][:, IDX_R]
    lo_p, hi_p = np.percentile(phi_r, [0.5, 99.5]); lo_r, hi_r = np.percentile(r_r, [0.5, 99.5])
    pad_p, pad_r = 0.1 * (hi_p - lo_p), 0.1 * (hi_r - lo_r)
    pg = np.linspace(lo_p - pad_p, hi_p + pad_p, 140)
    rg = np.linspace(lo_r - pad_r, hi_r + pad_r, 140)
    PG, RG = np.meshgrid(pg, rg)
    Z = np.zeros((PG.size, 12))                     # other 10 standardised features = 0
    Z[:, IDX_PHI] = (PG.ravel() - data.mean[IDX_PHI]) / data.scale[IDX_PHI]
    Z[:, IDX_R] = (RG.ravel() - data.mean[IDX_R]) / data.scale[IDX_R]
    rng = np.random.default_rng(0)
    vi = rng.choice(len(data.raw["val"]), size=min(500, len(data.raw["val"])), replace=False)
    vp, vr, vy = data.raw["val"][vi, IDX_PHI], data.raw["val"][vi, IDX_R], data.y["val"][vi]
    for i, (res, ttl) in enumerate(zip(panels, titles)):
        ax = fig.add_subplot(1, 3, i + 1)
        if res is None:
            ax.text(.5, .5, "not trained yet", ha="center", transform=ax.transAxes)
            ax.set_title(ttl, fontsize=9)
            continue
        P = res.viz_fn(Z).reshape(PG.shape)
        cf = ax.contourf(PG, RG, P, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=.85, vmin=0, vmax=1)
        ax.contour(PG, RG, P, levels=[0.5], colors="k", linewidths=1.5)
        ax.scatter(vp[vy == 0], vr[vy == 0], s=6, c="#08306b", edgecolors="w", linewidths=.2, label="STRAIGHT (val)")
        ax.scatter(vp[vy == 1], vr[vy == 1], s=6, c="#b2182b", edgecolors="w", linewidths=.2, label="GENTLE TURN (val)")
        ax.set_xlabel("phi (rad)"); ax.set_ylabel("r (rad/s)")
        ax.set_title(ttl, fontsize=9)
        if i == 0:
            ax.legend(fontsize=6, loc="upper left")
        if i == 2:
            fig.colorbar(cf, ax=ax, label="P(GENTLE TURN)")
    fig.suptitle("Figure 5 - 2-D slice of the 12-D model: vary (phi, r), other 10 standardised inputs = 0", fontsize=10)


def draw_sweep(fig, cands, minimal, crit, thr, baselines):
    fig.clear()
    if not cands:
        return _msg(fig, "Run the sweep to see the complexity-vs-performance plot")
    cands = sorted(cands, key=lambda c: (len(c.hidden), sum(c.hidden), c.n_params))
    x = np.arange(len(cands))
    labels = [f"{arch_short(c.hidden)}\np={c.n_params}" for c in cands]
    specs = [("loss", "Validation BCE loss"), ("f1", "Validation F1"), ("auc", "Validation ROC-AUC")]
    axes = fig.subplots(3, 1, sharex=True)
    mi = cands.index(minimal) if minimal in cands else None
    for ax, (k, ttl) in zip(axes, specs):
        ax.plot(x, [c.val[k] for c in cands], "o-", color="#1f77b4")
        if mi is not None:
            ax.axvspan(mi - .4, mi + .4, color="#2ca02c", alpha=.2)
            ax.plot(mi, cands[mi].val[k], "*", color="#d62728", ms=16, label="Minimum viable architecture")
        if k == crit:
            ax.axhline(thr, color="#d62728", ls="--", lw=1, label=f"target ≥ {thr:g}")
        for nm, ls in ((N_LR, ":"), (N_SVM, "-.")):
            b = baselines.get(nm)
            if b is not None and not np.isnan(b.val.get(k, np.nan)):
                ax.axhline(b.val[k], color="gray", ls=ls, lw=1, label=f"{nm}")
        ax.set_ylabel(ttl, fontsize=8); ax.grid(alpha=.3)
        ax.legend(fontsize=6, loc="best")
    axes[-1].set_xticks(x); axes[-1].set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    axes[-1].set_xlabel("Architecture (hidden sizes) / total trainable parameters p")
    fig.suptitle("Minimum-architecture search: complexity vs validation performance", fontsize=10)


def arch_short(hidden):
    return "[]" if not hidden else "[" + ",".join(map(str, hidden)) + "]"


# =============================================================================
# 6. Results table & report text
# =============================================================================
def order_results(results):
    names = list(results.keys())
    fixed = [n for n in FIXED_ORDER if n in results]
    rest = [n for n in names if n not in FIXED_ORDER]
    return [results[n] for n in fixed + rest]


def build_table(results):
    ms = order_results(results)
    f3 = lambda d, a, b, c: f"{d[a]:.3f} / {d[b]:.3f} / {d[c]:.3f}"
    rows = {
        "Test accuracy": [f"{m.test['acc']:.4f}" for m in ms],
        "STRAIGHT precision / recall / F1": [f3(m.test, "p0", "r0", "f0") for m in ms],
        "GENTLE TURN precision / recall / F1": [f3(m.test, "p1", "r1", "f1") for m in ms],
        "Test ROC-AUC": [f"{m.test['auc']:.4f}" for m in ms],
        "— validation —": [""] * len(ms),
        "Val accuracy": [f"{m.val['acc']:.4f}" for m in ms],
        "Val F1 (GENTLE TURN)": [f"{m.val['f1']:.4f}" for m in ms],
        "Val ROC-AUC": [f"{m.val['auc']:.4f}" for m in ms],
        "Val BCE loss": ["n/a" if np.isnan(m.val["loss"]) else f"{m.val['loss']:.4f}" for m in ms],
        "— model —": [""] * len(ms),
        "Architecture": [m.arch for m in ms],
        "Trainable params": [m.n_params for m in ms],
        "Best epoch / epochs run": [f"{m.best_epoch}/{m.epochs_run}" if m.best_epoch else "-" for m in ms],
    }
    return pd.DataFrame(rows, index=[m.name for m in ms]).T


def build_report_html(data, results, last_hp):
    R = results
    f = lambda v: "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    g = lambda n: R.get(n)
    lr, svm, m0, m1, m2, m3 = g(N_LR), g(N_SVM), g("MLP 0"), g("MLP 1"), g("MLP 2"), g("MLP 3")
    need = "<i>(train this model to see numbers)</i>"
    h = ["<h2>Experiment summary</h2>"]
    if data is None:
        return "<p>No data loaded.</p>"
    ids = data.ids
    h.append(f"<p><b>Dataset:</b> {data.source} &nbsp;|&nbsp; <b>seed (generation + flight split):</b> {data.seed} "
             f"&nbsp;|&nbsp; rows: {len(data.df)} &nbsp;|&nbsp; flights: {sum(len(v) for v in ids.values())}</p>")
    h.append(f"<p><b>Flight-level split:</b> train {len(ids['train'])} / val {len(ids['val'])} / test {len(ids['test'])} flights "
             f"({len(data.y['train'])}/{len(data.y['val'])}/{len(data.y['test'])} rows). "
             f"<b>Disjointness proof:</b> |train∩val|={len(data.inter['train∩val'])}, "
             f"|train∩test|={len(data.inter['train∩test'])}, |val∩test|={len(data.inter['val∩test'])} → "
             f"<b>{'DISJOINT ✔' if data.disjoint else 'OVERLAP ✘'}</b>.</p>")
    h.append("<p><b>Preprocessing:</b> 12 state features only (flight_id, time excluded); mean/std fitted on TRAINING rows only; "
             "scale=1 where std=0.</p>")
    if R:
        h.append("<h3>Run configuration (per model)</h3><table border='1' cellspacing='0' cellpadding='3'>"
                 "<tr><th>Model</th><th>Architecture</th><th>Activation</th><th>Optimizer / LR / WD</th><th>Batch</th>"
                 "<th>Max ep / patience</th><th>Seed</th><th>Best ep</th></tr>")
        for m in order_results(R):
            if m.kind == "mlp":
                hp = m.hp
                h.append(f"<tr><td>{m.name}</td><td>{m.arch}</td><td>{hp['act']}</td><td>Adam / {hp['lr']:g} / {hp['wd']:g}</td>"
                         f"<td>{hp['bs']}</td><td>{hp['epochs']} / {hp['patience']}</td><td>{hp['seed']}</td>"
                         f"<td>{m.best_epoch} (ran {m.epochs_run})</td></tr>")
            else:
                h.append(f"<tr><td>{m.name}</td><td>{m.arch}</td><td>–</td><td>{m.hp.get('model','')}</td><td>full</td><td>–</td><td>–</td><td>–</td></tr>")
        h.append("</table>")
    else:
        h.append("<p><i>No models trained yet – answers below fill in automatically once you train models.</i></p>")

    h.append("<h2>Conceptual guide &amp; data-backed answers</h2>")
    qa = []

    # Q1
    t = ("Logistic regression minimises binary cross-entropy of σ(w·x+b), giving calibrated probabilities; a linear SVM minimises "
         "hinge loss + ||w||² (margin maximisation) and gives a signed distance score. Both predict with sign(w·x+b), i.e. a "
         "single hyperplane in 12-D, so both inherit the same limitation: they cannot carve out two disconnected turn regions "
         "around a straight region.")
    if lr and svm:
        t += (f" <b>Here:</b> LR test acc={f(lr.test['acc'])}, AUC={f(lr.test['auc'])}; SVM test acc={f(svm.test['acc'])}, "
              f"AUC={f(svm.test['auc'])} – nearly identical, as expected for the same model class.")
    qa.append(("1. LR vs linear SVM objectives; shared limitation", t))

    # Q2
    t = "Compare validation first, then test."
    if m1 and lr and svm:
        bv = max(lr.val["auc"], svm.val["auc"]); bt = max(lr.test["auc"], svm.test["auc"])
        t += (f" MLP 1 val AUC={f(m1.val['auc'])} vs best linear {f(bv)} (val F1 {f(m1.val['f1'])} vs {f(max(lr.val['f1'], svm.val['f1']))}); "
              f"test AUC={f(m1.test['auc'])} vs {f(bt)}, test acc={f(m1.test['acc'])} vs {f(max(lr.test['acc'], svm.test['acc']))}. "
              + ("→ <b>Yes, MLP 1 improves on both linear baselines.</b>" if (m1.val["auc"] > bv and m1.test["auc"] > bt)
                 else "→ MLP 1 does <b>not</b> clearly beat both baselines on both splits; check noise level, training and early stopping."))
    else:
        t += " " + need
    qa.append(("2. Does the 1-hidden-layer MLP beat both linear baselines?", t))

    # Q3
    tr = data.raw["train"]; y = data.y["train"]
    r0, r1 = tr[y == 0, IDX_R], tr[y == 1, IDX_R]
    t = (f"STRAIGHT rows sit near (phi, r)=(0,0); left turns have positive and right turns negative (phi, r) (or vice-versa), but both are label 1. "
         f"A hyperplane w·x+b=0 splits the plane into only two half-spaces, so it would have to put turn-left on one side and turn-right "
         f"on the other, with STRAIGHT in between – impossible with one label per side. Training data: mean r = {r0.mean():.4f} (STRAIGHT) vs "
         f"{r1.mean():.4f} (TURN) – the class means almost coincide, while std(r) = {r0.std():.4f} vs {r1.std():.4f}. Only the "
         f"<i>magnitude</i> |r| separates the classes, and no linear function of r can express |r|.")
    qa.append(("3. Why linear models struggle with left + right turns", t))

    # Q4
    lin = [m for m in R.values() if m.kind == "mlp" and m.activation != "ReLU"]
    t = ("ReLU(a)=max(0,a) bends the mapping. With two units, |r| = ReLU(r)+ReLU(−r), so one hidden layer with 2 neurons can already "
         "build a magnitude feature that a later neuron thresholds. Without ReLU, W₂(W₁x+b₁)+b₂ = (W₂W₁)x+(W₂b₁+b₂) is again one linear map, "
         "so any stack of linear layers is equivalent to logistic regression.")
    if lin and lr:
        l = lin[0]
        t += f" <b>Measured:</b> {l.name} {l.arch} → test acc={f(l.test['acc'])}, AUC={f(l.test['auc'])} vs LR acc={f(lr.test['acc'])}, AUC={f(lr.test['auc'])}."
    else:
        t += " (Train a model with the activation switched to Linear to verify this experimentally.)"
    mn = [m for m in R.values() if m.name.startswith("Minimal MLP")]
    if mn:
        t += f" <b>Minimum architecture found:</b> {mn[0].name} ({mn[0].n_params} params) meets the target."
    qa.append(("4. Role of ReLU; what if every layer were linear?", t))

    # Q5
    t = "MLP 0 (12→1 logit, BCE) is the logistic-regression model class."
    if m0 and lr:
        d = abs(m0.test["acc"] - lr.test["acc"]); da = abs(m0.test["auc"] - lr.test["auc"])
        t += (f" MLP 0 test acc={f(m0.test['acc'])}, AUC={f(m0.test['auc'])} vs LR {f(lr.test['acc'])}, {f(lr.test['auc'])} "
              f"(Δacc={d:.3f}, ΔAUC={da:.3f}) → " + ("<b>reproduces LR</b> (small differences come from Adam/early stopping/weight decay vs the L-BFGS solver)."
                                                    if d < 0.02 and da < 0.02 else
                                                    "noticeable gap: check preprocessing, regularisation (weight_decay), initialisation and the early-stopping epoch."))
    else:
        t += " " + need
    qa.append(("5. Does MLP 0 reproduce logistic regression?", t))

    # Q6
    t = ""
    if m1 and m2:
        gain = m2.val["loss"] < m1.val["loss"] - 0.01
        t = (f"Val loss: MLP 1 = {f(m1.val['loss'])}, MLP 2 = {f(m2.val['loss'])}; val AUC {f(m1.val['auc'])} vs {f(m2.val['auc'])}; "
             f"test acc {f(m1.test['acc'])} vs {f(m2.test['acc'])}. "
             + ("A second layer gave a visible validation-loss gain here. " if gain else
                "The second layer gives little or no gain. ")
             + "The pattern is essentially a function of |r| (and |phi|), which one hidden layer with a few ReLU units can already "
               "represent, so extra depth mostly adds parameters rather than needed capacity.")
    else:
        t = need
    qa.append(("6. Does a second hidden layer help?", t))

    # Q7
    items = []
    for m in order_results(R):
        if m.kind != "mlp" or not m.hist_train:
            continue
        b = m.best_epoch - 1
        tl, vl = m.hist_train[b], m.hist_val[b]
        end_v = m.hist_val[-1]
        if tl > 0.45 and abs(vl - tl) < 0.08:
            verdict = "high loss on both → underfitting / limited capacity"
        elif end_v - vl > 0.02 and m.epochs_run > m.best_epoch:
            verdict = "val loss rose after the best epoch while train kept falling → mild overfitting (early stopping used)"
        elif vl - tl > 0.1:
            verdict = "large train/val gap → overfitting"
        elif m.best_epoch == m.epochs_run == m.hp.get("epochs"):
            verdict = "train and val fall together but the best epoch is the last one → still improving at max epochs"
        else:
            verdict = "train and val move together → converged"
        items.append(f"<li>{m.name}: best ep {m.best_epoch}, train={tl:.4f}, val={vl:.4f} → {verdict}</li>")
    qa.append(("7. Do train and validation losses move together?", "<ul>" + "".join(items) + "</ul>" if items else need))

    # Q8
    best = next((m for m in (m1, m2, m3) if m), None)
    if best:
        cm = best.test["cm"]
        low = 0 if best.test["r0"] < best.test["r1"] else 1
        t = (f"For {best.name} the test recall is STRAIGHT={f(best.test['r0'])}, GENTLE TURN={f(best.test['r1'])} → class "
             f"<b>{CLASS_NAMES[low]}</b> has lower recall. Confusion matrix [[TN={cm[0,0]}, FP={cm[0,1]}],[FN={cm[1,0]}, TP={cm[1,1]}]]: "
             f"{cm[0,1]} straight rows were called turns (false alarms) and {cm[1,0]} turn rows were called straight (missed turns). "
             "In this generator such errors typically occur at turn onset/exit, where |r| is still small (use the matrix counts above to check).")
    else:
        t = need
    qa.append(("8. Which class has lower recall; what do the mistakes look like?", t))

    # Q9
    mm = [m for m in R.values() if m.kind == "mlp" and m.hist_train]
    if mm:
        lt = min(mm, key=lambda m: m.hist_train[m.best_epoch - 1]); lv = min(mm, key=lambda m: m.val["loss"])
        t = (f"Lowest training loss: {lt.name} ({lt.hist_train[lt.best_epoch-1]:.4f}); lowest validation loss: {lv.name} ({lv.val['loss']:.4f}). "
             + ("They are the same model here, but this is not guaranteed. " if lt is lv else "They differ → training loss alone would pick the wrong model. ")
             + "Training loss only measures fit to seen flights; a bigger network can always lower it by memorising flight-specific noise, so selection must use held-out validation flights.")
    else:
        t = need
    qa.append(("9. Does the lowest training loss mean the best validation loss?", t))

    # Q10
    ds = [(k, g(k)) for k in ("MLP 1", "MLP 2", "MLP 3") if g(k)]
    if len(ds) >= 2:
        s = ", ".join(f"{k}: val loss {x.val['loss']:.4f} / AUC {x.val['auc']:.4f}" for k, x in ds)
        mono = all(ds[i + 1][1].val["loss"] < ds[i][1].val["loss"] - 0.005 for i in range(len(ds) - 1))
        t = (f"{s}. " + ("Depth improved the loss monotonically here, but gains are small relative to the cost." if mono else
                          "Depth did <b>not</b> improve performance consistently.") +
             " More layers add parameters, make optimisation harder (vanishing gradients, more local structure) and can overfit; "
             "capacity beyond what the boundary needs is wasted.")
    else:
        t = need
    qa.append(("10. Did deeper networks consistently improve performance?", t))

    # Q11
    t = ("Samples inside one flight are strongly correlated (neighbouring time steps look almost the same). If rows from the same "
         "flight appear in both train and test, the model is scored on near-duplicates and the metrics are inflated. Using the identical "
         f"flight-level split for every model (here: {'disjoint ✔' if data.disjoint else 'OVERLAP ✘'}) makes differences in metrics attributable to the "
         "model, not to an easier/harder test set, and keeps tuning (on validation) separate from the final test.")
    qa.append(("11. Why the exact same flight-level split for every model?", t))

    # Q12
    t = ("No. Each input is a single 12-variable snapshot; the model never sees earlier states, so it cannot use trends such as a "
         "growing yaw rate. To use temporal information, build input windows of the last k states (e.g. 12×k flattened or a 2-D tensor) "
         "from the <i>same flight only</i>, or use sequence models (RNN/GRU/LSTM, 1-D CNN, Transformer) and label per window/time step; the "
         "flight-level split must be kept so windows of one flight never straddle splits.")
    qa.append(("12. Does this MLP use temporal information?", t))

    for q, a in qa:
        h.append(f"<h4>{q}</h4><p>{a}</p>")

    h.append("<h2>Conclusion (auto-generated)</h2>")
    if lr and svm and m1:
        h.append(f"<p>Logistic regression (test AUC {f(lr.test['auc'])}) and the linear SVM ({f(svm.test['auc'])}) share a linear boundary and "
                 f"behave alike; the 1-hidden-layer ReLU MLP reaches test AUC {f(m1.test['auc'])} / accuracy {f(m1.test['acc'])}, "
                 "showing the benefit of a learned nonlinear representation. Extra depth is not automatically better.</p>")
    else:
        h.append("<p><i>Train LR, SVM and MLP 1 to generate the comparison.</i></p>")
    return "<html><body style='font-family:Segoe UI,Arial;font-size:10pt'>" + "".join(h) + "</body></html>"


# =============================================================================
# 7. GUI helpers
# =============================================================================
class PlotWidget(QtWidgets.QWidget):
    def __init__(self, w=6, h=4, toolbar=True):
        super().__init__()
        self.fig = Figure(figsize=(w, h), tight_layout=True)
        self.canvas = FigureCanvas(self.fig)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if toolbar:
            lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas)

    def draw_with(self, fn, *a):
        fn(self.fig, *a)
        self.canvas.draw_idle()


def fill_table(tbl, headers, rows, highlight=()):
    tbl.clear()
    tbl.setColumnCount(len(headers)); tbl.setRowCount(len(rows))
    tbl.setHorizontalHeaderLabels(headers)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            it = QtWidgets.QTableWidgetItem(str(v))
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
            if i in highlight:
                it.setBackground(QtGui.QColor(190, 235, 190))
            tbl.setItem(i, j, it)
    tbl.resizeColumnsToContents()


def dspin(lo, hi, val, dec=4, step=0.1):
    s = QtWidgets.QDoubleSpinBox()
    s.setDecimals(dec); s.setRange(lo, hi); s.setValue(val); s.setSingleStep(step)
    return s


def ispin(lo, hi, val):
    s = QtWidgets.QSpinBox()
    s.setRange(lo, hi); s.setValue(val)
    return s


# =============================================================================
# 8. Main window
# =============================================================================
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Part (c) - MLP Flight-Mode Recognition Lab  |  UET Lahore")
        self.resize(1400, 900)
        self.data = None
        self.results = {}            # name -> ModelResult
        self.sweep = {"cands": [], "minimal": None, "crit": "auc", "thr": 0.95}
        self.worker = None
        self.last_hp = None
        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)
        self._build_tab1(); self._build_tab2(); self._build_tab3(); self._build_tab4(); self._build_tab5()
        self.tabs.currentChanged.connect(self._on_tab)
        self.generate_data()

    # ------------------------------------------------------------------ Tab 1
    def _build_tab1(self):
        w = QtWidgets.QWidget(); self.tabs.addTab(w, "1 · Data & Split")
        lay = QtWidgets.QHBoxLayout(w)
        left = QtWidgets.QVBoxLayout(); lay.addLayout(left, 3)
        gb = QtWidgets.QGroupBox("Data source"); fl = QtWidgets.QFormLayout(gb)
        self.sp_seed = ispin(0, 999999, 42); self.sp_nfl = ispin(10, 500, 50)
        self.sp_noise = dspin(0.0, 10.0, 1.0, 2, 0.1)
        fl.addRow("Random seed (generator + flight split):", self.sp_seed)
        fl.addRow("Number of flights:", self.sp_nfl)
        fl.addRow("Measurement-noise multiplier:", self.sp_noise)
        b1 = QtWidgets.QPushButton("Generate synthetic flights"); b1.clicked.connect(self.generate_data)
        b2 = QtWidgets.QPushButton("Load CSV (flight_id,time,12 features,label)"); b2.clicked.connect(self.load_csv_dialog)
        fl.addRow(b1); fl.addRow(b2)
        left.addWidget(gb)
        self.lbl_verdict = QtWidgets.QLabel(); self.lbl_verdict.setWordWrap(True)
        self.lbl_verdict.setStyleSheet("font-size:11pt;padding:6px;")
        left.addWidget(self.lbl_verdict)
        self.tbl_split = QtWidgets.QTableWidget(); left.addWidget(self.tbl_split, 2)
        left.addWidget(QtWidgets.QLabel("Training-only standardisation statistics (applied unchanged to val/test):"))
        self.tbl_std = QtWidgets.QTableWidget(); left.addWidget(self.tbl_std, 3)
        self.plot_data = PlotWidget(5, 4); lay.addWidget(self.plot_data, 2)

    def generate_data(self):
        try:
            seed = self.sp_seed.value()
            df = generate_synthetic(self.sp_nfl.value(), 300, self.sp_noise.value(), seed)
            self.set_data(DataBundle(df, seed, f"Synthetic generator (flights={self.sp_nfl.value()}, "
                                              f"noise×{self.sp_noise.value():g}, seed={seed})"))
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Data error", str(e))

    def load_csv_dialog(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open CSV", "", "CSV (*.csv)")
        if p:
            try:
                self.set_data(load_csv(p, self.sp_seed.value()))
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "Data error", str(e))

    def set_data(self, data):
        self.data = data
        self.results.clear(); self.sweep = {"cands": [], "minimal": None, "crit": "auc", "thr": 0.95}
        d = data
        ok = d.disjoint and d.all_covered
        self.lbl_verdict.setText(
            f"<b>{'✔ flight_id sets are 100% DISJOINT' if ok else '✘ OVERLAP DETECTED'}</b> &nbsp; "
            f"|train∩val|={len(d.inter['train∩val'])}, |train∩test|={len(d.inter['train∩test'])}, "
            f"|val∩test|={len(d.inter['val∩test'])}<br>Source: {d.source}")
        self.lbl_verdict.setStyleSheet(f"font-size:10pt;padding:6px;background:{'#d8f3d8' if ok else '#f8d0d0'};")
        rows = []
        for k, nm in (("train", "Training"), ("val", "Validation"), ("test", "Test")):
            ids = d.ids[k]; y = d.y[k]
            s = ", ".join(map(str, ids)); s = s if len(s) < 90 else s[:87] + "..."
            rows.append([nm, len(ids), len(y), f"{100*y.mean():.1f}%", s])
        fill_table(self.tbl_split, ["Split", "# flights", "# rows", "% GENTLE TURN", "flight_ids"], rows)
        fill_table(self.tbl_std, ["Feature", "Train mean", "Train std", "Scale used"],
                   [[f, f"{d.mean[i]:.5f}", f"{d.std[i]:.5f}", f"{d.scale[i]:.5f}"] for i, f in enumerate(FEATURES)])

        def scatter(fig):
            fig.clear(); ax = fig.add_subplot(111)
            X, y = d.raw["train"], d.y["train"]
            idx = np.random.default_rng(0).choice(len(X), min(2500, len(X)), replace=False)
            for c, col in ((0, "#1f77b4"), (1, "#d62728")):
                m = y[idx] == c
                ax.scatter(X[idx][m, IDX_PHI], X[idx][m, IDX_R], s=5, alpha=.5, c=col, label=CLASS_NAMES[c])
            ax.set_xlabel("phi (rad)"); ax.set_ylabel("r (rad/s)"); ax.grid(alpha=.3); ax.legend()
            ax.set_title("Training rows in the (phi, r) plane")
        self.plot_data.draw_with(scatter)
        self.refresh_all()
        if hasattr(self, "log"):
            self.log.appendPlainText(f"[data] {d.source}; split {len(d.ids['train'])}/{len(d.ids['val'])}/{len(d.ids['test'])} flights; "
                                     f"results cleared.")

    # ------------------------------------------------------------------ Tab 2
    def _build_tab2(self):
        w = QtWidgets.QWidget(); self.tabs.addTab(w, "2 · MLP Builder & Trainer")
        lay = QtWidgets.QHBoxLayout(w)
        left = QtWidgets.QVBoxLayout(); lay.addLayout(left, 2)

        gb = QtWidgets.QGroupBox("Runtime architecture editor (hidden layers / perceptrons per layer)")
        v = QtWidgets.QVBoxLayout(gb)
        top = QtWidgets.QHBoxLayout()
        self.sp_nlayers = ispin(0, 5, 1)
        bplus = QtWidgets.QPushButton("+ Add layer"); bminus = QtWidgets.QPushButton("− Remove layer")
        bplus.clicked.connect(lambda: self.sp_nlayers.setValue(self.sp_nlayers.value() + 1))
        bminus.clicked.connect(lambda: self.sp_nlayers.setValue(self.sp_nlayers.value() - 1))
        top.addWidget(QtWidgets.QLabel("Hidden layers (0–5):")); top.addWidget(self.sp_nlayers)
        top.addWidget(bplus); top.addWidget(bminus); top.addStretch()
        v.addLayout(top)
        self.layer_row = QtWidgets.QHBoxLayout(); v.addLayout(self.layer_row)
        self.layer_spins = []
        self.lbl_arch = QtWidgets.QLabel(); self.lbl_arch.setStyleSheet("font-weight:bold;color:#114;")
        self.lbl_arch.setWordWrap(True)
        v.addWidget(self.lbl_arch)
        left.addWidget(gb)
        self.sp_nlayers.valueChanged.connect(self._set_layers)

        gh = QtWidgets.QGroupBox("Training hyper-parameters (lab defaults)"); fl = QtWidgets.QFormLayout(gh)
        self.sp_lr = dspin(1e-6, 1.0, 0.001, 6, 0.0005)
        self.sp_wd = dspin(0.0, 1.0, 1e-4, 6, 1e-4)
        self.sp_bs = ispin(1, 100000, 64); self.sp_ep = ispin(1, 5000, 300); self.sp_pat = ispin(1, 1000, 20)
        self.sp_mseed = ispin(0, 999999, 0)
        self.cb_act = QtWidgets.QComboBox(); self.cb_act.addItems(["ReLU", "Linear (Identity)"])
        self.cb_act.currentIndexChanged.connect(self._update_arch_label)
        for lbl, wd in (("Learning rate (Adam):", self.sp_lr), ("Weight decay:", self.sp_wd),
                        ("Mini-batch size:", self.sp_bs), ("Max epochs:", self.sp_ep),
                        ("Early-stop patience (val loss):", self.sp_pat), ("Model seed:", self.sp_mseed),
                        ("Hidden activation:", self.cb_act)):
            fl.addRow(lbl, wd)
        left.addWidget(gh)

        ga = QtWidgets.QGroupBox("Train"); g = QtWidgets.QGridLayout(ga)
        btns = [("Baselines (LR, Linear SVM, LR+|r|)", self.train_baselines),
                ("Standard MLPs 0,1,2,3 (16 per layer)", self.train_standard),
                ("Custom runtime MLP", self.train_custom),
                ("Train EVERYTHING (baselines + MLP 0–3)", self.train_all)]
        self.job_buttons = []
        for i, (t, fn) in enumerate(btns):
            b = QtWidgets.QPushButton(t); b.clicked.connect(fn); g.addWidget(b, i // 2, i % 2); self.job_buttons.append(b)
        self.btn_stop = QtWidgets.QPushButton("■ Stop"); self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_job)
        g.addWidget(self.btn_stop, 2, 0, 1, 2)
        left.addWidget(ga)
        left.addStretch()

        right = QtWidgets.QVBoxLayout(); lay.addLayout(right, 3)
        self.progress = QtWidgets.QProgressBar(); self.lbl_status = QtWidgets.QLabel("Idle")
        right.addWidget(self.progress); right.addWidget(self.lbl_status)
        self.plot_curve = PlotWidget(6, 3.2); right.addWidget(self.plot_curve, 3)
        self.tbl_models = QtWidgets.QTableWidget(); right.addWidget(self.tbl_models, 2)
        self.log = QtWidgets.QPlainTextEdit(); self.log.setReadOnly(True); right.addWidget(self.log, 2)
        self._set_layers(1)

    def _set_layers(self, n):
        n = int(n)
        defaults = [16, 8, 8, 4, 4]
        while len(self.layer_spins) < n:
            s = ispin(1, 512, defaults[len(self.layer_spins)])
            s.valueChanged.connect(self._update_arch_label)
            self.layer_spins.append(s)
        while len(self.layer_spins) > n:
            s = self.layer_spins.pop(); s.setParent(None); s.deleteLater()
        while self.layer_row.count():
            self.layer_row.takeAt(0)
        for i, s in enumerate(self.layer_spins):
            col = QtWidgets.QVBoxLayout()
            col.addWidget(QtWidgets.QLabel(f"Layer {i+1}")); col.addWidget(s)
            self.layer_row.addLayout(col)
        self.layer_row.addStretch()
        self._update_arch_label()

    def _hidden(self):
        return [s.value() for s in self.layer_spins]

    def _act(self):
        return "ReLU" if self.cb_act.currentIndex() == 0 else "Linear"

    def _update_arch_label(self, *_):
        h = self._hidden()
        m = build_mlp(h, self._act())
        npar = sum(p.numel() for p in m.parameters())
        self.lbl_arch.setText(f"{arch_str(h, self._act())}   |   trainable parameters: {npar}"
                              + ("   (no hidden layer = logistic-regression class)" if not h else ""))

    def _hp(self):
        return dict(lr=self.sp_lr.value(), wd=self.sp_wd.value(), bs=self.sp_bs.value(), epochs=self.sp_ep.value(),
                    patience=self.sp_pat.value(), seed=self.sp_mseed.value(), act=self._act())

    # ----- job control
    def start_job(self, fn, on_done):
        if self.worker is not None and self.worker.isRunning():
            return
        if self.data is None:
            self.generate_data()
        self.set_busy(True)
        self.worker = Worker(fn)
        self.worker.progress.connect(lambda p, s: (self.progress.setValue(p), self.lbl_status.setText(s)))
        self.worker.log.connect(self.log.appendPlainText)
        self.worker.done.connect(lambda out: self._job_done(out, on_done))
        self.worker.failed.connect(self._job_failed)
        self.worker.start()

    def set_busy(self, busy):
        for b in self.job_buttons + [self.btn_sweep]:
            b.setEnabled(not busy)
        self.btn_stop.setEnabled(busy)

    def stop_job(self):
        if self.worker:
            self.worker.stop_requested = True
            self.lbl_status.setText("Stopping after current epoch ...")

    def _job_failed(self, tb):
        self.set_busy(False); self.log.appendPlainText(tb)
        QtWidgets.QMessageBox.critical(self, "Training error", tb[-1500:])

    def _job_done(self, out, on_done):
        self.set_busy(False)
        on_done(out)
        self.refresh_all()

    def _merge(self, out):
        for r in out:
            self.results[r.name] = r
            self.last_result = r

    def train_baselines(self):
        d, seed = self.data, self._hp()["seed"]
        self.start_job(lambda w: run_tasks(w, baseline_tasks(d, seed)), self._merge)

    def train_standard(self):
        d, hp = self.data, self._hp()
        tasks = [mlp_task(d, f"MLP {k}{act_suffix(hp)}", [16] * k, hp) for k in range(4)]
        self.last_hp = hp
        self.start_job(lambda w: run_tasks(w, tasks), self._merge)

    def train_custom(self):
        d, hp, h = self.data, self._hp(), self._hidden()
        tasks = [mlp_task(d, f"Custom MLP {arch_short(h)}{act_suffix(hp)}", h, hp)]
        self.last_hp = hp
        self.start_job(lambda w: run_tasks(w, tasks), self._merge)

    def train_all(self):
        d, hp = self.data, self._hp()
        tasks = baseline_tasks(d, hp["seed"]) + [mlp_task(d, f"MLP {k}{act_suffix(hp)}", [16] * k, hp) for k in range(4)]
        self.last_hp = hp
        self.start_job(lambda w: run_tasks(w, tasks), self._merge)

    # ------------------------------------------------------------------ Tab 3
    def _build_tab3(self):
        w = QtWidgets.QWidget(); self.tabs.addTab(w, "3 · Minimum Architecture Finder")
        lay = QtWidgets.QHBoxLayout(w)
        left = QtWidgets.QVBoxLayout(); lay.addLayout(left, 3)
        gb = QtWidgets.QGroupBox("Search grid"); fl = QtWidgets.QFormLayout(gb)
        self.chk_zero = QtWidgets.QCheckBox("include 0 hidden layers (linear control)"); self.chk_zero.setChecked(True)
        self.ed_one = QtWidgets.QLineEdit("1,2,3,4,6,8,16")
        self.ed_two = QtWidgets.QLineEdit("2-2,4-2,4-4,8-8,16-16")
        self.ed_three = QtWidgets.QLineEdit("")
        self.ed_three.setPlaceholderText("optional, e.g. 4-4-4,8-8-8")
        self.cb_crit = QtWidgets.QComboBox(); self.cb_crit.addItems(["Validation ROC-AUC", "Validation F1"])
        self.sp_thr = dspin(0.0, 1.0, 0.95, 3, 0.01)
        self.cb_crit.currentIndexChanged.connect(lambda i: self.sp_thr.setValue(0.95 if i == 0 else 0.90))
        fl.addRow(self.chk_zero)
        fl.addRow("1 hidden layer sizes:", self.ed_one)
        fl.addRow("2 hidden layers (a-b):", self.ed_two)
        fl.addRow("3 hidden layers (a-b-c):", self.ed_three)
        fl.addRow("Target criterion:", self.cb_crit)
        fl.addRow("Target threshold (≥):", self.sp_thr)
        self.btn_sweep = QtWidgets.QPushButton("▶ Run minimum-architecture sweep")
        self.btn_sweep.clicked.connect(self.run_sweep)
        fl.addRow(self.btn_sweep)
        left.addWidget(gb)
        self.lbl_sweep = QtWidgets.QLabel("Uses the hyper-parameters, activation and seed from Tab 2 and the exact same split / early stopping.")
        self.lbl_sweep.setWordWrap(True); self.lbl_sweep.setStyleSheet("font-weight:bold;padding:4px;")
        left.addWidget(self.lbl_sweep)
        self.tbl_sweep = QtWidgets.QTableWidget(); left.addWidget(self.tbl_sweep, 3)
        info = QtWidgets.QLabel(
            "<b>ReLU intuition:</b> the STRAIGHT region is the band |r| ≈ 0, which a linear model cannot express, but "
            "|r| = ReLU(r) + ReLU(−r). Two hidden perceptrons (one hidden layer, <b>[2]</b>) are therefore theoretically enough to "
            "build the magnitude feature; the output neuron then thresholds it. In practice noise, the other 10 features and "
            "optimisation may need a few more units – the sweep finds the smallest network that actually reaches your target "
            "(fewest hidden layers first, then fewest total perceptrons).")
        info.setWordWrap(True); info.setStyleSheet("background:#eef4ff;padding:6px;"); left.addWidget(info)
        self.plot_sweep = PlotWidget(6, 6); lay.addWidget(self.plot_sweep, 4)

    def run_sweep(self):
        try:
            archs = []
            if self.chk_zero.isChecked():
                archs.append([])
            archs += parse_arch_list(self.ed_one.text())
            two = parse_arch_list(self.ed_two.text()); three = parse_arch_list(self.ed_three.text())
            if any(len(a) != 2 for a in two) or any(len(a) != 3 for a in three):
                raise ValueError("2-hidden entries need 2 sizes (a-b); 3-hidden entries need 3 sizes (a-b-c)")
            archs += two + three
            archs = [a for i, a in enumerate(archs) if a not in archs[:i]]
            if not archs:
                raise ValueError("Search grid is empty")
        except ValueError as e:
            return QtWidgets.QMessageBox.warning(self, "Search grid", str(e))
        d, hp = self.data, self._hp()
        crit = "auc" if self.cb_crit.currentIndex() == 0 else "f1"
        thr = self.sp_thr.value()
        have_base = all(n in self.results for n in (N_LR, N_SVM))
        tasks = ([] if have_base else baseline_tasks(d, hp["seed"]))
        tasks += [mlp_task(d, f"Cand {arch_short(a)}{act_suffix(hp)}", a, hp) for a in archs]
        self.last_hp = hp

        def on_done(out):
            base = [r for r in out if r.kind == "linear"]
            cands = [r for r in out if r.kind == "mlp"]
            for r in base:
                self.results[r.name] = r
            minimal = pick_minimal(cands, crit, thr)
            self.sweep = dict(cands=cands, minimal=minimal, crit=crit, thr=thr)
            if minimal is not None:
                for k in [k for k in self.results if k.startswith("Minimal MLP")]:
                    del self.results[k]
                mr = copy.copy(minimal); mr.name = f"Minimal MLP {arch_short(minimal.hidden)}{act_suffix(hp)}"
                self.results[mr.name] = mr
                self.lbl_sweep.setText(
                    f"✔ Minimum viable architecture: hidden = {arch_short(minimal.hidden)} "
                    f"({len(minimal.hidden)} hidden layer(s), {sum(minimal.hidden)} perceptrons, {minimal.n_params} params) "
                    f"→ val {crit.upper()} = {minimal.val[crit]:.4f} ≥ {thr:g}")
                self.lbl_sweep.setStyleSheet("font-weight:bold;padding:4px;background:#d8f3d8;")
            else:
                best = max(cands, key=lambda c: c.val[crit]) if cands else None
                self.lbl_sweep.setText(f"✘ No candidate reached val {crit.upper()} ≥ {thr:g}."
                                       + (f" Best: {arch_short(best.hidden)} with {best.val[crit]:.4f}." if best else ""))
                self.lbl_sweep.setStyleSheet("font-weight:bold;padding:4px;background:#f8d0d0;")
        self.start_job(lambda w: run_tasks(w, tasks), on_done)

    def refresh_sweep(self):
        s = self.sweep
        cands = sorted(s["cands"], key=lambda c: (len(c.hidden), sum(c.hidden), c.n_params))
        rows = []
        for i, c in enumerate(cands):
            rows.append([i + 1, arch_short(c.hidden), len(c.hidden), sum(c.hidden), c.n_params, c.best_epoch,
                         f"{c.val['loss']:.4f}", f"{c.val['f1']:.4f}", f"{c.val['auc']:.4f}",
                         "✔" if c.val[s["crit"]] >= s["thr"] else "✘"])
        hl = {cands.index(s["minimal"])} if s["minimal"] in cands else set()
        fill_table(self.tbl_sweep, ["#", "Hidden sizes", "Layers", "Perceptrons", "Params", "Best ep", "Val loss",
                                    "Val F1", "Val AUC", "Meets target"], rows, hl)
        base = {n: self.results[n] for n in (N_LR, N_SVM) if n in self.results}
        self.plot_sweep.draw_with(draw_sweep, cands, s["minimal"], s["crit"], s["thr"], base)

    # ------------------------------------------------------------------ Tab 4
    def _build_tab4(self):
        w = QtWidgets.QWidget(); self.tabs.addTab(w, "4 · Lab Figures & Results")
        lay = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout(); lay.addLayout(top)
        b = QtWidgets.QPushButton("Refresh figures"); b.clicked.connect(self.refresh_figs)
        b1 = QtWidgets.QPushButton("Export all figures (PNG)"); b1.clicked.connect(self.export_figs)
        b2 = QtWidgets.QPushButton("Export results table (CSV)"); b2.clicked.connect(self.export_table)
        self.cb_fig5 = QtWidgets.QComboBox(); self.cb_fig5.currentIndexChanged.connect(lambda *_: self.refresh_fig5())
        for x in (b, b1, b2, QtWidgets.QLabel("Figure 5 MLP:"), self.cb_fig5):
            top.addWidget(x)
        top.addStretch()
        self.fig_tabs = QtWidgets.QTabWidget(); lay.addWidget(self.fig_tabs)
        self.figw = []
        for t in ("Fig 1 Learning curves", "Fig 2 Validation", "Fig 3 Confusion (test)", "Fig 4 Test metrics",
                  "Fig 5 Decision slice"):
            pw = PlotWidget(9, 5); self.figw.append(pw); self.fig_tabs.addTab(pw, t)
        self.tbl_results = QtWidgets.QTableWidget(); self.fig_tabs.addTab(self.tbl_results, "Results table")

    def ordered(self):
        return order_results(self.results)

    def refresh_fig5(self):
        name = self.cb_fig5.currentText()
        if name and self.data is not None:
            self.figw[4].draw_with(draw_fig5, self.ordered(), self.data, name)

    def refresh_figs(self):
        ms = self.ordered()
        mlps = [m.name for m in ms if m.kind == "mlp"]
        cur = self.cb_fig5.currentText()
        self.cb_fig5.blockSignals(True)
        self.cb_fig5.clear(); self.cb_fig5.addItems(mlps)
        pref = cur if cur in mlps else ("MLP 1" if "MLP 1" in mlps else (mlps[0] if mlps else ""))
        if pref:
            self.cb_fig5.setCurrentText(pref)
        self.cb_fig5.blockSignals(False)
        for pw, fn in zip(self.figw[:4], (draw_fig1, draw_fig2, draw_fig3, draw_fig4)):
            pw.draw_with(fn, ms, self.data, None)
        if pref:
            self.refresh_fig5()
        else:
            self.figw[4].draw_with(lambda f: _msg(f, "Figure 5: train an MLP first"))
        if self.results:
            df = build_table(self.results)
            fill_table(self.tbl_results, ["Metric"] + list(df.columns),
                       [[idx] + list(df.loc[idx]) for idx in df.index])
        else:
            fill_table(self.tbl_results, ["Metric"], [])

    def export_figs(self):
        if not self.results:
            return QtWidgets.QMessageBox.information(self, "Export", "Nothing to export yet - train models first.")
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose export folder")
        if not d:
            return
        ms = self.ordered()
        specs = [("fig1_learning_curves", draw_fig1, (10, 6)), ("fig2_validation_comparison", draw_fig2, (11, 5.5)),
                 ("fig3_test_confusion_matrices", draw_fig3, (13, 7)), ("fig4_test_metrics", draw_fig4, (12, 5.5))]
        for nm, fn, sz in specs:
            f = Figure(figsize=sz, tight_layout=True); fn(f, ms, self.data, None); f.savefig(os.path.join(d, nm + ".png"), dpi=200)
        name = self.cb_fig5.currentText()
        if name:
            f = Figure(figsize=(14, 5), tight_layout=True); draw_fig5(f, ms, self.data, name)
            f.savefig(os.path.join(d, "fig5_decision_slice.png"), dpi=200)
        if self.sweep["cands"]:
            f = Figure(figsize=(9, 9), tight_layout=True)
            base = {n: self.results[n] for n in (N_LR, N_SVM) if n in self.results}
            draw_sweep(f, self.sweep["cands"], self.sweep["minimal"], self.sweep["crit"], self.sweep["thr"], base)
            f.savefig(os.path.join(d, "min_architecture_sweep.png"), dpi=200)
        QtWidgets.QMessageBox.information(self, "Export", f"Figures saved to:\n{d}")

    def export_table(self):
        if not self.results:
            return QtWidgets.QMessageBox.information(self, "Export", "Nothing to export yet - train models first.")
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save table", "results_table.csv", "CSV (*.csv)")
        if p:
            build_table(self.results).to_csv(p, index_label="Metric")

    # ------------------------------------------------------------------ Tab 5
    def _build_tab5(self):
        w = QtWidgets.QWidget(); self.tabs.addTab(w, "5 · Lab Report & Conceptual Guide")
        lay = QtWidgets.QVBoxLayout(w)
        top = QtWidgets.QHBoxLayout(); lay.addLayout(top)
        b = QtWidgets.QPushButton("Refresh report"); b.clicked.connect(self.refresh_report)
        b2 = QtWidgets.QPushButton("Save report (HTML)"); b2.clicked.connect(self.save_report)
        top.addWidget(b); top.addWidget(b2); top.addStretch()
        self.report = QtWidgets.QTextBrowser(); lay.addWidget(self.report)

    def refresh_report(self):
        self.report.setHtml(build_report_html(self.data, self.results, self.last_hp))

    def save_report(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save report", "lab_report.html", "HTML (*.html)")
        if p:
            with open(p, "w", encoding="utf-8") as f:
                f.write(build_report_html(self.data, self.results, self.last_hp))

    # ------------------------------------------------------------------ refresh
    def refresh_all(self):
        ms = self.ordered()
        fill_table(self.tbl_models, ["Model", "Architecture", "Params", "Best ep", "Val loss", "Val AUC", "Test acc", "Test AUC"],
                   [[m.name, m.arch, m.n_params, m.best_epoch or "-",
                     "n/a" if np.isnan(m.val["loss"]) else f"{m.val['loss']:.4f}",
                     f"{m.val['auc']:.4f}", f"{m.test['acc']:.4f}", f"{m.test['auc']:.4f}"] for m in ms])
        last = getattr(self, "last_result", None)
        if last is not None and last.hist_train and last.name in self.results:
            self.plot_curve.draw_with(draw_fig1, [last])
        else:
            self.plot_curve.draw_with(lambda f: _msg(f, "Learning curve of the last trained MLP appears here"))
        self.refresh_sweep()
        self.refresh_figs()
        self.refresh_report()

    def _on_tab(self, i):
        pass


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
