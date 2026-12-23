"""
run_lab.py
----------
Linear Classification for Quadcopter Flight-Mode Recognition: full pipeline.

    python run_lab.py                # full lab (main model + learning curve + extensions)
    python run_lab.py --noise 1.0    # same, with measurement noise added to the main dataset
    python run_lab.py --quick        # fewer repeats, for a fast demo

Steps (manual sections in brackets):
  1. Generate 50 labelled flights                          [2]
  2. Check dataset, split by complete flight 35/7/8        [2.5, 3.1]
  3. Standardize with training statistics only             [3.2]
  4. Train logistic regression with mini-batches,
     early stopping on validation loss, restore best       [3.3 - 3.5]
  5. Evaluate once on test, Figures 1-6 + results table    [4]
  6. Learning-curve experiment (7..35 training flights)    [5]
  7. Optional extensions (noise, threshold, |r| feature,
     feature subsets)                                      [7]
All outputs go to ./outputs/
"""

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from quad_sim import (SIM_CONFIG, NOISE_STD, STATE_COLS, CLASS_NAMES,
                      generate_dataset, check_dataset)
from logreg import (StandardScaler, LogisticRegressionGD, classification_metrics,
                    roc_curve, bce_from_logits)

C_STRAIGHT, C_TURN = "#1f77b4", "#d62728"
MODEL_CONFIG = dict(lr=0.01, optimizer="sgd", batch_size=64, max_epochs=200,
                    l2=1e-4, patience=15, seed=7)
SPLIT_SEED = 2024
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True,
                     "grid.alpha": 0.3, "font.size": 10})


# =============================================================== utilities
def log(msg=""):
    print(msg, flush=True)
    LOG_LINES.append(msg)


LOG_LINES = []


def savefig(fig, name, out):
    path = os.path.join(out, name)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    log(f"  saved {name}")


def split_flights(data, seed=SPLIT_SEED, n_train=35, n_val=7, n_test=8, tries=5000):
    """Assign whole flights to train/val/test, stratified at flight level.

    Among `tries` seeded random permutations, keep the one whose split-wise
    GENTLE TURN fractions are closest to the overall fraction.
    """
    rng = np.random.default_rng(seed)
    ids = np.array(sorted(data["flight_id"].unique()))
    turn_s = data.groupby("flight_id")["label"].sum().reindex(ids).values
    count = data.groupby("flight_id")["label"].size().reindex(ids).values
    overall = turn_s.sum() / count.sum()
    best, best_score = None, np.inf
    for _ in range(tries):
        perm = rng.permutation(len(ids))
        parts = (perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:])
        fr = [turn_s[p].sum() / count[p].sum() for p in parts]
        score = max(abs(f - overall) for f in fr)
        if score < best_score:
            best, best_score = parts, score
    return {k: np.sort(ids[p]) for k, p in zip(["train", "val", "test"], best)}


def get_xy(data, flights, rng=None, features=STATE_COLS):
    """Select whole flights, drop bookkeeping columns, shuffle rows within the split."""
    d = data[data["flight_id"].isin(flights)]
    if rng is not None:
        d = d.iloc[rng.permutation(len(d))]
    return d[features].values.astype(float), d["label"].values.astype(int), d


def train_eval(data, splits, features=STATE_COLS, model_cfg=MODEL_CONFIG,
               feature_fn=None, verbose=False, row_seed=0):
    """Fit scaler on train only, train with early stopping, return model + metrics."""
    rng = np.random.default_rng(row_seed)
    Xtr, ytr, _ = get_xy(data, splits["train"], rng, features)
    Xva, yva, _ = get_xy(data, splits["val"], rng, features)
    Xte, yte, _ = get_xy(data, splits["test"], rng, features)
    if feature_fn is not None:
        Xtr, Xva, Xte = feature_fn(Xtr), feature_fn(Xva), feature_fn(Xte)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xva_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)
    model = LogisticRegressionGD(**model_cfg).fit(Xtr_s, ytr, Xva_s, yva, verbose=verbose)
    res = {}
    for name, X, y in [("train", Xtr_s, ytr), ("val", Xva_s, yva), ("test", Xte_s, yte)]:
        prob = model.predict_proba(X)
        m = classification_metrics(y, prob)
        m["bce"] = bce_from_logits(model.decision_function(X), y)
        m["prob"], m["y"] = prob, y
        res[name] = m
    return model, scaler, res


# =============================================================== figures
def fig1_trajectories(traj, flights, out):
    fig, axes = plt.subplots(2, len(flights), figsize=(5.2 * len(flights), 8.4))
    for j, fid in enumerate(flights):
        f = traj[traj["flight_id"] == fid]
        ax, axz = axes[0, j], axes[1, j]
        for seg, s in f.groupby("segment"):
            c = C_TURN if s["label"].iloc[0] == 1 else C_STRAIGHT
            ls = "-" if s["label"].iloc[0] == 1 else "--"
            ax.plot(s["x"], s["y"], ls, color=c, lw=2)
            axz.plot(s["time"], s["z"], ls, color=c, lw=2)
            ex = s[~s["keep"]]
            ax.plot(ex["x"], ex["y"], ".", color="0.55", ms=3)
        ax.plot(f["x"].iloc[0], f["y"].iloc[0], "k^", ms=9, label="start")
        ax.plot(f["x"].iloc[-1], f["y"].iloc[-1], "ks", ms=8, label="end")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.set_title(f"Flight {fid}: x-y path ({f['time'].iloc[-1]:.1f} s)")
        zm = f["z"].mean()
        axz.set_ylim(zm - 1.0, zm + 1.0)
        axz.set_xlabel("time [s]"); axz.set_ylabel("altitude z [m]")
        axz.set_title(f"Flight {fid}: altitude vs time")
    handles = [Line2D([], [], color=C_STRAIGHT, ls="--", lw=2, label="STRAIGHT (0)"),
               Line2D([], [], color=C_TURN, ls="-", lw=2, label="GENTLE TURN (1)"),
               Line2D([], [], color="0.55", marker=".", ls="", label="excluded transition (±0.5 s)"),
               Line2D([], [], color="k", marker="^", ls="", label="start"),
               Line2D([], [], color="k", marker="s", ls="", label="end")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("Figure 1 - Example chronological trajectories")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(out, "fig1_trajectories.png")); plt.close(fig)
    log("  saved fig1_trajectories.png")


def fig2_class_distribution(data, splits, out):
    names = ["train", "val", "test"]
    counts = np.array([[(data[data.flight_id.isin(splits[s])].label == c).sum() for c in (0, 1)]
                       for s in names])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs = np.arange(3); w = 0.38
    for c, col, off in [(0, C_STRAIGHT, -w / 2), (1, C_TURN, w / 2)]:
        bars = ax.bar(xs + off, counts[:, c], w, color=col, label=f"{CLASS_NAMES[c]} ({c})")
        for b, n, tot in zip(bars, counts[:, c], counts.sum(1)):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{n}\n({100 * n / tot:.1f}%)",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(xs, [f"{s.capitalize()}\n({len(splits[s])} flights)" for s in names])
    ax.set_ylabel("number of samples"); ax.set_ylim(0, counts.max() * 1.25)
    ax.set_title("Figure 2 - Class distribution per split (transition samples excluded)")
    ax.legend()
    savefig(fig, "fig2_class_distribution.png", out)
    return counts


def fig3_learning_curves(model, out):
    h = model.history
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    a1.plot(h["epoch"], h["train_loss"], label="training BCE", color="tab:blue")
    a1.plot(h["epoch"], h["val_loss"], label="validation BCE", color="tab:orange")
    a1.axvline(model.best_epoch, color="k", ls=":", label=f"min val loss (epoch {model.best_epoch})")
    a1.plot(model.best_epoch, h["val_loss"][model.best_epoch - 1], "k*", ms=12)
    a1.set_xlabel("epoch"); a1.set_ylabel("binary cross-entropy [nats]")
    a1.set_title("Loss vs epoch"); a1.legend()
    a2.plot(h["epoch"], h["train_acc"], label="training accuracy", color="tab:blue")
    a2.plot(h["epoch"], h["val_acc"], label="validation accuracy", color="tab:orange")
    a2.axvline(model.best_epoch, color="k", ls=":", label="selected epoch")
    best_acc_ep = int(np.argmax(h["val_acc"])) + 1
    a2.plot(best_acc_ep, h["val_acc"][best_acc_ep - 1], "g^", ms=9,
            label=f"max val accuracy (epoch {best_acc_ep})")
    a2.set_xlabel("epoch"); a2.set_ylabel("accuracy")
    a2.set_title("Accuracy vs epoch (threshold 0.5)"); a2.legend()
    fig.suptitle(f"Figure 3 - Learning curves ({model.stop_reason})")
    savefig(fig, "fig3_learning_curves.png", out)
    return best_acc_ep


def fig4_confusion(m, out, name="fig4_confusion_test.png", title="Figure 4 - Test confusion matrix"):
    cm = m["confusion"]
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({100 * cm[i, j] / cm[i].sum():.1f}% of row)",
                    ha="center", va="center", color="white" if cm[i, j] > (cm.min() + cm.max()) / 2 else "black")
    labels = ["STRAIGHT (0)", "GENTLE TURN (1)"]
    ax.set_xticks([0, 1], labels); ax.set_yticks([0, 1], labels)
    ax.set_xlabel("predicted label"); ax.set_ylabel("true label")
    ax.set_title(f"{title}\nacc={m['accuracy']:.3f}, threshold 0.5, GENTLE TURN = 1")
    ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.046)
    savefig(fig, name, out)


def fig5_roc(res, out):
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    for split, col in [("train", "tab:blue"), ("val", "tab:orange"), ("test", "tab:red")]:
        fpr, tpr, _ = roc_curve(res[split]["y"], res[split]["prob"])
        ax.plot(fpr, tpr, color=col, lw=2 if split == "test" else 1.2,
                label=f"{split} (AUC = {res[split]['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance (AUC = 0.5)")
    ax.set_xlabel("false positive rate (STRAIGHT predicted as TURN)")
    ax.set_ylabel("true positive rate (TURN recall)")
    ax.set_title("Figure 5 - ROC curve, P(GENTLE TURN)")
    ax.legend(loc="lower right"); ax.set_aspect("equal")
    savefig(fig, "fig5_roc.png", out)


def fig6_features(data, splits, model, scaler, out):
    tr = data[data.flight_id.isin(splits["train"])]
    feats = [("phi", "roll phi [rad]"), ("r", "yaw rate r [rad/s]"),
             ("vz", "vertical velocity vz [m/s]"), ("theta", "pitch theta [rad]")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (f, lab) in zip(axes.flat[[0, 1, 3, 4]], feats):
        bins = np.linspace(tr[f].quantile(0.002), tr[f].quantile(0.998), 60)
        for c, col in [(0, C_STRAIGHT), (1, C_TURN)]:
            ax.hist(tr.loc[tr.label == c, f], bins=bins, alpha=0.55, color=col, density=True,
                    label=CLASS_NAMES[c])
        ax.set_xlabel(lab); ax.set_ylabel("density"); ax.set_title(f"{f} by class (training)")
        ax.legend()
    # phi vs r scatter with the learned boundary projected onto (phi, r)
    ax = axes[0, 2]
    sub = tr.sample(min(4000, len(tr)), random_state=0)
    for c, col in [(0, C_STRAIGHT), (1, C_TURN)]:
        s = sub[sub.label == c]
        ax.scatter(s["phi"], s["r"], s=5, alpha=0.4, color=col, label=CLASS_NAMES[c])
    # boundary: other standardized features held at 0 (their training mean)
    i_phi, i_r = STATE_COLS.index("phi"), STATE_COLS.index("r")
    w, b = model.w, model.b
    phis = np.linspace(sub.phi.min(), sub.phi.max(), 50)
    if abs(w[i_r]) > 1e-9:
        r_line = scaler.mean_[i_r] - scaler.scale_[i_r] * (b + w[i_phi] * (phis - scaler.mean_[i_phi])
                                                          / scaler.scale_[i_phi]) / w[i_r]
        ax.plot(phis, r_line, "k-", lw=2, label="linear boundary (others at mean)")
    ax.set_ylim(sub.r.min() * 1.1, sub.r.max() * 1.1)
    ax.set_xlabel("roll phi [rad]"); ax.set_ylabel("yaw rate r [rad/s]")
    ax.set_title("phi vs r: two TURN lobes around STRAIGHT cluster"); ax.legend(markerscale=3, fontsize=8)
    # learned weights
    ax = axes[1, 2]
    order = np.argsort(-np.abs(model.w))
    cols = ["tab:green" if model.w[i] > 0 else "tab:purple" for i in order]
    ax.barh([STATE_COLS[i] for i in order][::-1], model.w[order][::-1], color=cols[::-1])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("weight on standardized feature (+ pushes to TURN)")
    ax.set_title(f"Learned weights (bias b = {model.b:+.3f})")
    fig.suptitle("Figure 6 - Feature distributions, phi-r scatter and learned weights")
    savefig(fig, "fig6_feature_distributions.png", out)


# =============================================================== experiments
def learning_curve_experiment(data, splits, out, repeats=5):
    sizes = [7, 14, 21, 28, 35]
    rows = []
    for n in sizes:
        for rep in range(repeats):
            rng = np.random.default_rng(1000 * n + rep)
            sub_train = np.sort(rng.choice(splits["train"], size=n, replace=False))
            sp = dict(train=sub_train, val=splits["val"], test=splits["test"])
            cfg = dict(MODEL_CONFIG, seed=MODEL_CONFIG["seed"] + rep)
            model, _, res = train_eval(data, sp, model_cfg=cfg, row_seed=rep)
            rows.append(dict(n_flights=n, repeat=rep, n_samples=len(res["train"]["y"]),
                             test_acc=res["test"]["accuracy"], test_auc=res["test"]["roc_auc"],
                             val_acc=res["val"]["accuracy"], best_epoch=model.best_epoch))
        log(f"  {n:2d} flights: test acc {np.mean([r['test_acc'] for r in rows if r['n_flights']==n]):.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "learning_curve_runs.csv"), index=False)
    g = df.groupby("n_flights").agg(samples=("n_samples", "mean"), acc_mean=("test_acc", "mean"),
                                    acc_std=("test_acc", "std"), auc_mean=("test_auc", "mean"),
                                    auc_std=("test_auc", "std")).reset_index()
    g.to_csv(os.path.join(out, "learning_curve_summary.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(g.n_flights, g.acc_mean, yerr=g.acc_std, marker="o", capsize=4, label="test accuracy")
    ax.errorbar(g.n_flights, g.auc_mean, yerr=g.auc_std, marker="s", capsize=4, label="test ROC-AUC")
    ax.axhline(0.5, color="k", ls=":", lw=1, label="chance level")
    for _, r in g.iterrows():
        ax.annotate(f"{int(r.samples)} samples", (r.n_flights, r.acc_mean), textcoords="offset points",
                    xytext=(0, -16), ha="center", fontsize=8)
    ax.set_xticks(g.n_flights); ax.set_ylim(0.3, 1.0)
    ax.set_xlabel("number of training flights (val/test flights fixed)"); ax.set_ylabel("score")
    ax.set_title(f"Figure 7 - Learning curve, mean ± std over {repeats} flight selections")
    ax.legend()
    savefig(fig, "fig7_learning_curve_flights.png", out)
    return g


def nonlinear_feats(X):
    """Extension 6: append |phi|, |r|, |p| to the 12 raw features."""
    i = [STATE_COLS.index(c) for c in ("phi", "r", "p")]
    return np.hstack([X, np.abs(X[:, i])])


def extensions(data_seed, splits, data, res_main, model_main, out):
    ext = {}
    # --- E1: measurement-noise sweep (same flights, same split)
    rows = []
    for scale in [0.0, 1.0, 2.0, 4.0, 8.0]:
        _, d_noisy = generate_dataset(seed=data_seed, noise_scale=scale)
        for name, fn in [("linear (12 raw features)", None), ("12 raw + |phi|,|r|,|p|", nonlinear_feats)]:
            _, _, res = train_eval(d_noisy, splits, feature_fn=fn)
            rows.append(dict(noise_scale=scale, model=name, test_acc=res["test"]["accuracy"],
                             test_auc=res["test"]["roc_auc"]))
    e1 = pd.DataFrame(rows); e1.to_csv(os.path.join(out, "ext1_noise_sweep.csv"), index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for name, s in e1.groupby("model", sort=False):
        ax.plot(s.noise_scale, s.test_acc, "o-", label=f"{name}: accuracy")
        ax.plot(s.noise_scale, s.test_auc, "s--", label=f"{name}: ROC-AUC")
    ax.set_xlabel(f"noise multiplier (x base std {NOISE_STD})".replace("'", ""), fontsize=8)
    ax.set_ylabel("test score"); ax.set_title("Extension 1 - Effect of measurement noise")
    ax.legend(fontsize=8)
    savefig(fig, "ext1_noise_sweep.png", out)
    ext["noise"] = e1

    # --- E3: threshold chosen on validation (max balanced accuracy), applied to test once
    yv, pv = res_main["val"]["y"], res_main["val"]["prob"]
    thr = np.linspace(0.05, 0.95, 181)
    bal = [0.5 * (((pv >= t) & (yv == 1)).sum() / (yv == 1).sum()
                  + ((pv < t) & (yv == 0)).sum() / (yv == 0).sum()) for t in thr]
    t_best = float(thr[int(np.argmax(bal))])
    m_t = classification_metrics(res_main["test"]["y"], res_main["test"]["prob"], threshold=t_best)
    ext["threshold"] = dict(threshold=t_best, test=m_t)

    # --- E5: feature subsets
    subsets = {"all 12": STATE_COLS, "phi, r": ["phi", "r"], "phi, r, p": ["phi", "r", "p"],
               "position only (x,y,z)": ["x", "y", "z"], "vz, theta": ["vz", "theta"]}
    rows = []
    for name, f in subsets.items():
        _, _, res = train_eval(data, splits, features=f)
        rows.append(dict(features=name, test_acc=res["test"]["accuracy"], test_auc=res["test"]["roc_auc"],
                         recall_straight=res["test"]["recall_straight"], recall_turn=res["test"]["recall_turn"]))
    e5 = pd.DataFrame(rows); e5.to_csv(os.path.join(out, "ext5_feature_subsets.csv"), index=False)
    ext["subsets"] = e5

    # --- E6: nonlinear features |phi|, |r|, |p| (still logistic regression)
    model_nl, scaler_nl, res_nl = train_eval(data, splits, feature_fn=nonlinear_feats)
    ext["nonlinear"] = res_nl
    fig4_confusion(res_nl["test"], out, "ext6_confusion_abs_features.png",
                   "Ext. 6 - Test confusion, 12 raw + |phi|,|r|,|p|")
    # decision-rule baseline |r| > threshold chosen on training data
    tr = data[data.flight_id.isin(splits["train"])]
    te = data[data.flight_id.isin(splits["test"])]
    cand = np.linspace(0.0, 0.2, 401)
    accs = [((np.abs(tr.r) > c).astype(int) == tr.label).mean() for c in cand]
    c_best = float(cand[int(np.argmax(accs))])
    ext["abs_r_rule"] = dict(threshold=c_best,
                             test_acc=float(((np.abs(te.r) > c_best).astype(int) == te.label).mean()))

    # comparison bar chart
    labels = ["Logistic reg.\n12 raw", f"Logistic reg.\nval-tuned thr={t_best:.2f}",
              "Logistic reg.\n12 raw + |phi|,|r|,|p|", f"Rule |r| > {c_best:.3f}\n(train-fit)"]
    accs_t = [res_main["test"]["accuracy"], m_t["accuracy"], res_nl["test"]["accuracy"],
              ext["abs_r_rule"]["test_acc"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar(labels, accs_t, color=["tab:gray", "tab:olive", "tab:green", "tab:cyan"])
    for b, a in zip(bars, accs_t):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.01, f"{a:.3f}", ha="center")
    ax.axhline(0.5, color="k", ls=":", lw=1); ax.set_ylim(0, 1.08)
    ax.set_ylabel("test accuracy"); ax.set_title("Extensions 3 & 6 - Linear vs magnitude-aware features")
    savefig(fig, "ext6_comparison.png", out)
    return ext


# =============================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42, help="simulator seed")
    ap.add_argument("--noise", type=float, default=0.0, help="noise multiplier for the main dataset (0 = none)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--quick", action="store_true", help="fewer learning-curve repeats, skip extensions")
    args = ap.parse_args()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.out)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()

    log("=" * 72)
    log("Linear Classification for Quadcopter Flight-Mode Recognition")
    log("=" * 72)
    log(f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, "
        f"matplotlib {matplotlib.__version__}")
    log(f"Seeds: simulator={args.seed}, split={SPLIT_SEED}, model init/shuffle={MODEL_CONFIG['seed']}")
    log(f"Measurement noise multiplier: {args.noise}")

    # ---- 1. data
    log("\n[1] Generating flights ...")
    traj, data = generate_dataset(seed=args.seed, noise_scale=args.noise)
    chk = check_dataset(data)
    traj.to_csv(os.path.join(out, "trajectories_full.csv"), index=False)
    data.to_csv(os.path.join(out, "dataset.csv"), index=False)
    dur = traj.groupby("flight_id")["time"].max() + SIM_CONFIG["dt"]
    nseg = traj.groupby("flight_id")["segment"].nunique()
    log(f"  {chk['n_flights']} flights, durations {dur.min():.1f}-{dur.max():.1f} s, "
        f"segments {nseg.min()}-{nseg.max()} per flight")
    log(f"  {len(traj)} total samples, {len(data)} kept after excluding +/-0.5 s transitions")
    log(f"  GENTLE TURN fraction (kept samples): {chk['turn_fraction']:.3f}")
    log(f"  checks: finite={chk['all_finite']}, labels in {{0,1}}, both classes in every flight=True")
    log(f"  schema: {', '.join(data.columns)}")

    # ---- 2. split
    log("\n[2] Splitting by complete flight (stratified at flight level) ...")
    splits = split_flights(data)
    for k in splits:
        log(f"  {k:5s} ({len(splits[k])} flights): {splits[k].tolist()}")
    s_tr, s_va, s_te = (set(splits[k]) for k in ("train", "val", "test"))
    disjoint = not (s_tr & s_va or s_tr & s_te or s_va & s_te)
    log(f"  flight IDs disjoint across splits: {disjoint}  "
        f"(train&val={len(s_tr & s_va)}, train&test={len(s_tr & s_te)}, val&test={len(s_va & s_te)})")
    assert disjoint and len(s_tr | s_va | s_te) == chk["n_flights"]
    pd.DataFrame([(fid, k) for k in splits for fid in splits[k]], columns=["flight_id", "split"]) \
        .sort_values("flight_id").to_csv(os.path.join(out, "flight_split.csv"), index=False)

    # ---- 3-4. train
    log(f"\n[3] Training logistic regression {MODEL_CONFIG} ...")
    model, scaler, res = train_eval(data, splits, verbose=True)
    log(f"  epochs run: {model.epochs_run}, best (min val loss) epoch: {model.best_epoch}")
    log(f"  stopping reason: {model.stop_reason}")
    pd.DataFrame(dict(feature=STATE_COLS, train_mean=scaler.mean_, train_std=scaler.scale_,
                      weight=model.w)).to_csv(os.path.join(out, "scaler_and_weights.csv"), index=False)
    pd.DataFrame(model.history).to_csv(os.path.join(out, "training_history.csv"), index=False)

    # ---- 5. results
    log("\n[4] Results (threshold 0.5, GENTLE TURN = 1)")
    rows = []
    for k, nm in [("train", "Training"), ("val", "Validation"), ("test", "Test")]:
        m = res[k]
        y = m["y"]
        rows.append({"Split": nm, "Flights": len(splits[k]), "Samples": len(y),
                     "STRAIGHT": int((y == 0).sum()), "GENTLE TURN": int((y == 1).sum()),
                     "Accuracy": m["accuracy"], "Cross-entropy": m["bce"], "ROC-AUC": m["roc_auc"],
                     "Prec STRAIGHT": m["precision_straight"], "Rec STRAIGHT": m["recall_straight"],
                     "F1 STRAIGHT": m["f1_straight"], "Prec TURN": m["precision_turn"],
                     "Rec TURN": m["recall_turn"], "F1 TURN": m["f1_turn"]})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(out, "results_table.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 3):
        log(table.to_string(index=False))
    log(f"  test confusion matrix (rows true, cols pred):\n{res['test']['confusion']}")

    log("\n[5] Figures ...")
    turn_frac = traj.groupby("flight_id")["label"].mean()
    ex_flights = [int(turn_frac.index[np.argmin(np.abs(turn_frac - q))]) for q in (0.35, 0.5, 0.65)]
    fig1_trajectories(traj, ex_flights, out)
    fig2_class_distribution(data, splits, out)
    best_acc_ep = fig3_learning_curves(model, out)
    fig4_confusion(res["test"], out)
    fig5_roc(res, out)
    fig6_features(data, splits, model, scaler, out)

    # ---- 6. learning curve
    log("\n[6] Learning-curve experiment (7, 14, 21, 28, 35 training flights) ...")
    lc = learning_curve_experiment(data, splits, out, repeats=2 if args.quick else 5)

    # ---- 7. extensions
    ext = None
    if not args.quick:
        log("\n[7] Optional extensions ...")
        ext = extensions(args.seed, splits, data, res, model, out)
        log(f"  E3 val-tuned threshold {ext['threshold']['threshold']:.2f}: "
            f"test acc {ext['threshold']['test']['accuracy']:.3f}")
        log("  E5 feature subsets:\n" + ext["subsets"].round(3).to_string(index=False))
        log(f"  E6 |phi|,|r|,|p| added: test acc {ext['nonlinear']['test']['accuracy']:.3f}, "
            f"AUC {ext['nonlinear']['test']['roc_auc']:.3f}")
        log(f"  E6 rule |r| > {ext['abs_r_rule']['threshold']:.3f}: test acc {ext['abs_r_rule']['test_acc']:.3f}")
        log("  E1 noise sweep:\n" + ext["noise"].round(3).to_string(index=False))

    # ---- summary
    h = model.history
    i_sorted = np.argsort(-np.abs(model.w))
    summary = dict(
        seeds=dict(simulator=args.seed, split=SPLIT_SEED, model=MODEL_CONFIG["seed"]),
        simulator=SIM_CONFIG, noise_multiplier=args.noise, noise_std=NOISE_STD,
        model=MODEL_CONFIG, epochs_run=model.epochs_run, best_epoch=model.best_epoch,
        best_val_acc_epoch=best_acc_ep, stop_reason=model.stop_reason,
        splits={k: v.tolist() for k, v in splits.items()}, flights_disjoint=disjoint,
        results=table.to_dict(orient="records"),
        test_confusion=res["test"]["confusion"].tolist(),
        weights=dict(zip(STATE_COLS, model.w.round(4).tolist())), bias=round(model.b, 4),
        top_features=[STATE_COLS[i] for i in i_sorted[:4]],
        learning_curve=lc.to_dict(orient="records"),
    )
    if ext:
        summary["extensions"] = dict(
            val_threshold=ext["threshold"]["threshold"],
            val_threshold_test_acc=ext["threshold"]["test"]["accuracy"],
            abs_features_test_acc=ext["nonlinear"]["test"]["accuracy"],
            abs_features_test_auc=ext["nonlinear"]["test"]["roc_auc"],
            abs_r_rule=ext["abs_r_rule"])
    with open(os.path.join(out, "results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    log("\n" + "=" * 72)
    log("Key numbers for the interpretation questions")
    log("=" * 72)
    log(f"Q1 lowest val loss at epoch {model.best_epoch} (val BCE {h['val_loss'][model.best_epoch-1]:.4f});"
        f" highest val accuracy at epoch {best_acc_ep} ({max(h['val_acc']):.3f})")
    log(f"Q2 final-epoch train BCE {h['train_loss'][-1]:.4f}, val BCE {h['val_loss'][-1]:.4f}; "
        f"train/val/test acc {res['train']['accuracy']:.3f}/{res['val']['accuracy']:.3f}/{res['test']['accuracy']:.3f}")
    log(f"Q3 test recall STRAIGHT {res['test']['recall_straight']:.3f}, GENTLE TURN {res['test']['recall_turn']:.3f}")
    log(f"Q4 largest |weights|: " + ", ".join(f"{STATE_COLS[i]}={model.w[i]:+.3f}" for i in i_sorted[:4]))
    log(f"Q5 see fig6 phi-r scatter: turn samples form two lobes (phi,r>0 and phi,r<0)")
    if ext:
        log(f"   adding |phi|,|r|,|p| lifts test acc {res['test']['accuracy']:.3f} -> "
            f"{ext['nonlinear']['test']['accuracy']:.3f}")
    log(f"\nDone in {time.time() - t0:.1f} s. Outputs in {out}")
    with open(os.path.join(out, "run_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
