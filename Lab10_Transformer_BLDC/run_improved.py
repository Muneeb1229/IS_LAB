#!/usr/bin/env python3
"""
run_improved.py — Lab 10 extension: improved LSTM / Transformer (see bldc_improved.py).

  python run_improved.py train [--workers 4]    # 10 jobs, cached in results/plus__*.pkl
  python run_improved.py figures                 # comparison figures + CSV in execution_outputs/

Same dataset, same session-level split, train-only normalisation, checkpoint chosen on validation
loss, test split evaluated once per run.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bldc_lab_core as core       # noqa: E402
import bldc_improved as bi         # noqa: E402
import run_lab10 as base           # noqa: E402

RES, OUT = base.RES, base.OUT
PLUS = ["lstm_plus", "transformer_plus"]


def job_list():
    jobs = [(k, s) for k in ("transformer_plus",) for s in core.SEEDS]
    jobs += [("transformer_aug", 17)]                         # ablation: lab-spec Transformer + new training
    jobs += [(k, s) for k in ("lstm_plus",) for s in core.SEEDS]
    jobs += [("lstm_aug", s) for s in core.SEEDS]             # ablation: lab-spec LSTM + new training
    return jobs


def name(j):
    return f"plus__default__{j[0]}__s{j[1]}"


def _init():
    import torch
    torch.set_num_threads(1)


EPOCHS = None


def run_job(j):
    n = name(j)
    if (RES / f"{n}.pkl").exists():
        return n, "cached"
    data = base.load_dataset("default")
    f = open(RES / "logs" / f"{n}.txt", "w")
    log = lambda s: (f.write(s + "\n"), f.flush())
    log(f"$ job {n}: model={j[0]} seed={j[1]} ({core.MODEL_LABELS[j[0]]})")
    cfg = bi.PlusConfig() if EPOCHS is None else bi.PlusConfig(max_epochs=EPOCHS)
    r = bi.train_plus(j[0], data, j[1], cfg, log=log)
    import torch
    torch.save(r.model.state_dict(), RES / f"{n}.pt")
    r.model = None
    pickle.dump(r, open(RES / f"{n}.pkl", "wb"))
    return n, f"acc {r.metrics['accuracy']:.4f} f1 {r.metrics['macro_f1']:.4f} in {r.train_time_s:.0f}s ({r.epochs_run} ep, best {r.best_epoch})"


def cmd_train(a):
    global EPOCHS
    EPOCHS = a.epochs
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    if a.fresh:                                   # retrain instead of using cached results
        for p in RES.glob("plus__*"):
            p.unlink()
    t0 = time.time()
    if a.workers == 1:                            # e.g. one Colab GPU: run in-process
        for j in job_list():
            n, msg = run_job(j)
            print(f"[{time.time()-t0:7.0f}s] {n}: {msg}", flush=True)
        return
    with Pool(a.workers, initializer=_init) as pool:
        for n, msg in pool.imap_unordered(run_job, job_list()):
            print(f"[{time.time()-t0:7.0f}s] {n}: {msg}", flush=True)


def cmd_figures(a):
    import matplotlib.pyplot as plt
    OUT.mkdir(exist_ok=True)
    data = base.load_dataset("default")
    main = base.load_results("main")
    plus = base.load_results("plus")
    allr = [r for r in main if r.kind in ("lstm", "transformer")] + plus
    summ = core.summarise(allr)
    order = ["lstm", "lstm_aug", "lstm_plus", "transformer", "transformer_aug", "transformer_plus"]
    order = [k for k in order if k in summ]
    rows = []
    for k in order:
        s = summ[k]
        rs = [r for r in allr if r.kind == k]
        rows.append({"model": core.MODEL_LABELS[k], "kind": k, "n_seeds": len(rs), "params": s["params"][0],
                     **{f"{m}_mean": round(s[m][0], 4) for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1",
                                                                  "best_epoch", "epochs_run", "train_time_s")},
                     **{f"{m}_sd": round(s[m][1], 4) for m in ("accuracy", "macro_f1")},
                     "per_seed_acc": " / ".join(f"{r.metrics['accuracy']:.4f}" for r in sorted(rs, key=lambda r: r.seed)),
                     "test_errors": " / ".join(str(int((r.test_pred != r.test_y).sum())) for r in sorted(rs, key=lambda r: r.seed))})
    base.write_csv(OUT / "improved_summary.csv", rows)
    base.write_csv(OUT / "improved_runs.csv", [r.row() for r in plus])
    # 1) bar chart old vs new
    fig, ax = plt.subplots(figsize=(11, 4.2))
    xs = np.arange(len(order))
    m = [summ[k]["accuracy"][0] for k in order]; sd = [summ[k]["accuracy"][1] for k in order]
    bars = ax.bar(xs, m, 0.62, yerr=sd, capsize=4, color=[core.MODEL_COLORS[k] for k in order],
                  error_kw=dict(ecolor=core.THEME["text"], lw=1))
    for x, v, s_ in zip(xs, m, sd):
        ax.text(x, v + s_ + 0.006, f"{v*100:.2f} %", ha="center", fontsize=9)
    ax.set_xticks(xs, [core.MODEL_LABELS[k].replace(" + ", "\n+ ").replace(" (", "\n(") for k in order], fontsize=8)
    lo = min(m) - max(sd) - 0.05
    ax.set_ylim(max(0.0, lo), 1.02); ax.axhline(1.0, color=core.THEME["good"], ls=":", lw=1)
    ax.set_ylabel("test accuracy"); ax.set_title("Lab-spec vs improved models – test accuracy, mean ± sd (n = seeds run)")
    fig.savefig(OUT / "09_improved_comparison.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # 2) learning curves + confusions of the improved models
    for k in ("lstm_plus", "transformer_plus"):
        if any(r.kind == k for r in plus):
            core.plot_learning_curves(plus, k, OUT / f"09b_learning_curves_{k}.png")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for ax, k in zip(axes, ("lstm_plus", "transformer_plus")):
        cm = sum(r.cm for r in plus if r.kind == k)
        core._draw_cm(ax, cm, f"{core.MODEL_LABELS[k]}\ncounts pooled over 3 seeds (3 × 1,080)")
    fig.tight_layout(); fig.savefig(OUT / "09c_improved_confusion.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    # 3) remaining errors: event lags of misclassified test windows
    errs = []
    for r in plus:
        if r.kind not in ("lstm_plus", "transformer_plus"):
            continue
        wrong = data.idx["test"][r.test_pred != r.test_y]
        for i, p in zip(wrong, r.test_pred[r.test_pred != r.test_y]):
            ev = core.event_positions(data.X_raw[i])
            errs.append({"model": r.kind, "seed": r.seed, "index": int(i), "session": int(data.session_id[i]),
                         "true": core.CLASS_NAMES[data.y[i]], "pred": core.CLASS_NAMES[p],
                         "lag_front": ev[3] - ev[0], "lag_rear": ev[3] - ev[1], "lag_current": ev[3] - ev[2]})
    if errs:
        base.write_csv(OUT / "improved_errors.csv", errs)
    # 4) attention of the best Transformer+ on one test window of each class
    try:
        import torch
        best = max([r for r in plus if r.kind == "transformer_plus"], key=lambda r: r.metrics["accuracy"])
        mdl = bi.build_plus_model("transformer_plus")
        mdl.load_state_dict(torch.load(RES / f"plus__default__transformer_plus__s{best.seed}.pt")); mdl.eval()
        correct = data.idx["test"][best.test_pred == best.test_y]
        picks = [next(int(i) for i in correct if data.y[i] == c) for c in range(3)]
        fig, axes = plt.subplots(3, 2, figsize=(12, 8.5), gridspec_kw={"width_ratios": [2.2, 1]})
        for row, i in enumerate(picks):
            with torch.no_grad():
                _, maps = mdl(torch.from_numpy(data.X[i:i + 1]), return_attention=True)
            w = maps[-1][0].mean(0).numpy()               # last layer, mean over heads (64 x 64 tokens)
            ev = core.event_positions(data.X_raw[i])
            ax = axes[row, 0]
            for ch in range(4):
                ax.plot(data.X[i, :, ch], color=core.CHANNEL_COLORS[ch], lw=1)
                ax.axvline(ev[ch], color=core.CHANNEL_COLORS[ch], ls=":", lw=1)
            ax2 = ax.twinx(); ax2.grid(False)
            ax2.plot(np.arange(64) * 2 + 0.5, w.mean(0), color=core.THEME["text"], lw=1.8)
            ax2.set_yticks([])
            ax.set_title(f"true {core.CLASS_NAMES[data.y[i]]} – white: attention received (last layer, mean of heads)",
                         fontsize=9, loc="left", color=core.CLASS_COLORS[data.y[i]])
            ax.set_xlim(0, 127)
            a2 = axes[row, 1]; a2.imshow(w, origin="lower", cmap="viridis", aspect="auto", extent=[0, 128, 0, 128])
            a2.grid(False); a2.set_xlabel("key time step", fontsize=8); a2.set_ylabel("query", fontsize=8)
        fig.suptitle(f"Transformer+ (seed {best.seed}) – last-layer attention", color=core.THEME["text"], fontweight="bold")
        fig.tight_layout(); fig.savefig(OUT / "09d_improved_attention.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    except StopIteration:
        pass
    js = {"rows": rows, "errors": errs, "runs": [r.row() for r in plus],
          "per_class": {f"{r.kind}_s{r.seed}": r.per_class for r in plus},
          "cms": {f"{r.kind}_s{r.seed}": r.cm.tolist() for r in plus}}
    (OUT / "improved_summary.json").write_text(json.dumps(js, indent=2, default=float))
    print("improved figures written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--workers", type=int, default=4)
    t.add_argument("--epochs", type=int, default=None, help="override max epochs (default 80)")
    t.add_argument("--fresh", action="store_true", help="delete cached plus__* results first")
    sub.add_parser("figures")
    a = ap.parse_args()
    {"train": cmd_train, "figures": cmd_figures}[a.cmd](a)
