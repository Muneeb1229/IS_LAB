#!/usr/bin/env python3
"""
run_lab10.py — headless driver for Lab 10 (BLDC fault diagnosis: MLP vs LSTM vs Transformer).

  python run_lab10.py train   [--workers 4] [--epochs 60]   # all training jobs (main + Experiments A/B/C)
  python run_lab10.py figures                                 # all figures, CSV tables and summary JSON

Each training job is independent (one model, one seed, one dataset) and is run in its own
process with one PyTorch thread, so several jobs can share a multi-core CPU.
Results are cached in results/*.pkl so the figure step can be re-run without retraining.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bldc_lab_core as core  # noqa: E402

DATA = HERE / "bldc_synthetic_sequences.npz"
if not DATA.exists():                      # Lab_10/ sits inside the lab pack folder
    DATA = HERE.parent / "bldc_synthetic_sequences.npz"
RES = HERE / "results"
OUT = HERE / "execution_outputs"
VARIANTS = {"short": (10, 25), "default": (28, 55), "long": (70, 95)}   # Experiment B delay bands
RPM_TEST_LO = 2100.0                                                    # Experiment C hold-out


# ──────────────────────────────────────────────────────────────────────────────
# datasets
# ──────────────────────────────────────────────────────────────────────────────
def variant_path(name: str) -> Path:
    return DATA if name == "default" else HERE / "data" / f"bldc_lag_{name}.npz"


def make_variants() -> None:
    import bldc_generator as gen
    for name, (lo, hi) in VARIANTS.items():
        p = variant_path(name)
        if name == "default" or p.exists():
            continue
        p.parent.mkdir(exist_ok=True)
        X, y, sid, rpm, load, tr, va, te, meta = gen.generate(min_lag=lo, max_lag=hi)   # same seed 20261213
        np.savez_compressed(p, X=X, y=y, session_id=sid, rpm=rpm, load=load, train_idx=tr, val_idx=va,
                            test_idx=te, metadata_json=np.asarray(json.dumps(meta)))
        print(f"generated {p.name}: delay {lo}-{hi} samples, X {X.shape}")


def load_dataset(dataset: str) -> core.LabData:
    if dataset.startswith("lag_"):
        return core.load_lab_data(str(variant_path(dataset[4:])))
    if dataset == "rpm_holdout":
        d = core.load_lab_data(str(DATA))
        tr, va, te = core.rpm_holdout_split(d, RPM_TEST_LO)
        meta = dict(d.meta, split_rule=f"sessions with rpm >= {RPM_TEST_LO:.0f} held out for test")
        return core.build_lab_data(d.X_raw, d.y, d.session_id, d.rpm, d.load, tr, va, te, meta, expected=None)
    return core.load_lab_data(str(DATA))


# ──────────────────────────────────────────────────────────────────────────────
# jobs
# ──────────────────────────────────────────────────────────────────────────────
def job_list():
    jobs = []
    for kind in core.MODEL_KEYS:                       # main benchmark, Section 9/10
        for s in core.SEEDS:
            jobs.append(("main", kind, s, "default"))
    for s in core.SEEDS:                               # Experiment A
        jobs.append(("expA", "transformer_nope", s, "default"))
    for kind in core.MODEL_KEYS:                       # Experiment C
        jobs.append(("expC", kind, 17, "rpm_holdout"))
    for v in ("short", "long"):                        # Experiment B
        for kind in core.MODEL_KEYS:
            jobs.append(("expB", kind, 17, f"lag_{v}"))
    # longest jobs first so the pool finishes evenly
    cost = {"transformer": 6, "transformer_nope": 6, "lstm": 1, "mlp": 0}
    return sorted(jobs, key=lambda j: -cost[j[1]])


def job_name(j) -> str:
    return f"{j[0]}__{j[3]}__{j[1]}__s{j[2]}"


def _init_worker():
    import torch
    torch.set_num_threads(1)


def run_job(args):
    j, epochs = args
    name = job_name(j)
    pkl = RES / f"{name}.pkl"
    if pkl.exists():
        return name, "cached"
    data = load_dataset(j[3])
    logf = open(RES / "logs" / f"{name}.txt", "w")
    log = lambda s: (logf.write(s + "\n"), logf.flush())
    log(f"$ job {name}: model={j[1]} seed={j[2]} dataset={j[3]}")
    for ok, m in data.checks:
        log(f" {'OK ' if ok else 'BAD'} {m}")
    cfg = core.TrainConfig(max_epochs=epochs)
    r = core.train_model(j[1], data, j[2], cfg, log=log, keep_model=True)
    import torch
    torch.save(r.model.state_dict(), RES / f"{name}.pt")
    r.model = None
    with open(pkl, "wb") as f:
        pickle.dump(r, f)
    logf.close()
    return name, f"acc {r.metrics['accuracy']:.4f} in {r.train_time_s:.0f}s ({r.epochs_run} ep)"


def cmd_train(a):
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    make_variants()
    jobs = job_list()
    print(f"{len(jobs)} jobs on {a.workers} workers")
    t0 = time.time()
    if a.workers == 1:
        for j in jobs:
            name, msg = run_job((j, a.epochs))
            print(f"[{time.time()-t0:7.0f}s] {name}: {msg}", flush=True)
        return
    with Pool(a.workers, initializer=_init_worker) as pool:
        for name, msg in pool.imap_unordered(run_job, [(j, a.epochs) for j in jobs]):
            print(f"[{time.time()-t0:7.0f}s] {name}: {msg}", flush=True)


# ──────────────────────────────────────────────────────────────────────────────
# figures + tables
# ──────────────────────────────────────────────────────────────────────────────
def load_results(exp: str, dataset: str = None):
    out = []
    for p in sorted(RES.glob(f"{exp}__*.pkl")):
        r = pickle.load(open(p, "rb"))
        if dataset is None or p.name.split("__")[1] == dataset:
            out.append(r)
    return out


def load_model(exp, dataset, kind, seed):
    import torch
    m = core.build_model(kind)
    m.load_state_dict(torch.load(RES / f"{exp}__{dataset}__{kind}__s{seed}.pt"))
    m.eval()
    return m


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def exp_rows(results, label):
    rows = []
    for kind in dict.fromkeys(r.kind for r in results):
        acc = np.array([r.metrics["accuracy"] for r in results if r.kind == kind])
        f1 = np.array([r.metrics["macro_f1"] for r in results if r.kind == kind])
        rows.append({"label": label, "kind": kind, "n_seeds": len(acc),
                     "acc_mean": acc.mean(), "acc_sd": acc.std(ddof=1) if len(acc) > 1 else 0.0,
                     "f1_mean": f1.mean(), "f1_sd": f1.std(ddof=1) if len(f1) > 1 else 0.0,
                     "best_epoch": float(np.mean([r.best_epoch for r in results if r.kind == kind])),
                     "time_s": float(np.mean([r.train_time_s for r in results if r.kind == kind]))})
    return rows


def cmd_figures(a):
    OUT.mkdir(exist_ok=True)
    data = load_dataset("default")
    summary_json = {"checks": [[ok, m] for ok, m in data.checks],
                    "class_counts": data.class_count_table().tolist(),
                    "session_counts": data.session_count_table().tolist(),
                    "norm_mean": data.mu.ravel().tolist(), "norm_std": data.sigma.ravel().tolist()}
    write_csv(OUT / "normalization_stats.csv",
              [{"channel": core.CHANNEL_NAMES[c], "train_mean": float(data.mu.ravel()[c]),
                "train_std": float(data.sigma.ravel()[c])} for c in range(core.N_CH)])
    core.plot_class_counts(data, OUT / "00_class_counts.png")
    summary_json["example_indices"] = core.plot_sensor_examples(data, OUT / "01_sensor_examples.png")
    core.plot_class_means(data, OUT / "01b_class_mean_magnitude.png")

    main = load_results("main")
    for kind in core.MODEL_KEYS:
        core.plot_learning_curves(main, kind, OUT / f"02_learning_curves_{kind}.png")
    core.plot_learning_overlay(main, OUT / "02b_learning_curves_all_seed17.png")
    core.plot_confusions(main, OUT / "03_confusion_seed17.png")
    core.plot_confusions_pooled(main, OUT / "03b_confusion_pooled_normalised.png")
    summ = core.summarise(main)
    core.plot_model_comparison(summ, OUT / "04_model_comparison.png")
    pc = {k: np.array([r.per_class["f1"] for r in main if r.kind == k]) for k in core.MODEL_KEYS}
    core.plot_per_class_f1(pc, OUT / "04b_per_class_f1.png")
    write_csv(OUT / "benchmark_runs.csv", [r.row() for r in main])
    srows = []
    for k in core.MODEL_KEYS:
        s = summ[k]
        srows.append({"model": core.MODEL_LABELS[k], "params": s["params"][0],
                      **{f"{m}_mean": round(s[m][0], 4) for m in s if m != "params"},
                      **{f"{m}_sd": round(s[m][1], 4) for m in s if m != "params"}})
    write_csv(OUT / "benchmark_summary.csv", srows)
    pcrows = []
    for r in main:
        for c in range(3):
            pcrows.append({"model": core.MODEL_LABELS[r.kind], "seed": r.seed, "class": core.CLASS_NAMES[c],
                           **{m: round(r.per_class[m][c], 4) for m in ("precision", "recall", "f1")},
                           "support": r.per_class["support"][c]})
    write_csv(OUT / "per_class_metrics.csv", pcrows)
    for r in main:
        np.savetxt(OUT / f"confusion_{r.kind}_s{r.seed}.csv", r.cm, fmt="%d", delimiter=",")
    summary_json["main"] = {k: summ[k] for k in summ}
    summary_json["runs"] = [r.row() for r in main]
    summary_json["per_class"] = {f"{r.kind}_s{r.seed}": r.per_class for r in main}
    summary_json["cms"] = {f"{r.kind}_s{r.seed}": r.cm.tolist() for r in main}

    # attention maps: Transformer seed 17, one correct and one wrong test example
    tr17 = next(r for r in main if r.kind == "transformer" and r.seed == 17)
    model = load_model("main", "default", "transformer", 17)
    test_idx = data.idx["test"]
    correct = test_idx[tr17.test_pred == tr17.test_y]
    wrong = test_idx[tr17.test_pred != tr17.test_y]
    # pick a confidently-correct fault example (mechanical first) and the first wrong one
    ci = next(int(i) for i in correct if data.y[i] == 1)
    att = {}
    att["correct"] = core.plot_attention_maps(model, data, ci, OUT / "05_attention_correct.png", "CORRECT")
    if len(wrong):
        att["wrong"] = core.plot_attention_maps(model, data, int(wrong[0]), OUT / "05b_attention_incorrect.png", "INCORRECT")
    else:   # no error by this seed: take the least confident prediction instead
        conf = tr17.test_prob.max(1)
        att["wrong"] = core.plot_attention_maps(model, data, int(test_idx[np.argmin(conf)]),
                                                OUT / "05b_attention_incorrect.png", "LEAST CONFIDENT")
    picks = [next(int(i) for i in correct if data.y[i] == c) for c in range(3)]
    core.plot_attention_received(model, data, picks, OUT / "05c_attention_received.png")
    summary_json["attention"] = {k: {kk: vv for kk, vv in v.items() if kk != "maps"} for k, v in att.items()}
    summary_json["n_wrong_transformer_s17"] = int(len(wrong))

    # Experiment A
    rowsA = exp_rows(main, "with sinusoidal PE") + exp_rows(load_results("expA"), "no positional encoding")
    rowsA = [r for r in rowsA if r["kind"] in ("transformer", "transformer_nope")]
    for r in rowsA:
        r["kind"] = "transformer" if r["label"].startswith("with") else "transformer_nope"
    core.plot_experiment_bars(rowsA, OUT / "06_expA_positional_encoding.png",
                              "Experiment A – Transformer with / without positional encoding (3 seeds)")
    expA = load_results("expA")
    core.plot_learning_curves(expA, "transformer_nope", OUT / "06b_expA_learning_curves.png")
    summary_json["expA"] = rowsA
    summary_json["expA_runs"] = [r.row() for r in expA]

    # Experiment B
    rowsB = []
    for v, lab in [("short", "short 10–25"), ("default", "default 28–55"), ("long", "long 70–95")]:
        res = [r for r in main if r.seed == 17] if v == "default" else load_results("expB", f"lag_{v}")
        rowsB += exp_rows(res, lab)
    core.plot_experiment_bars(rowsB, OUT / "07_expB_delay_range.png",
                              "Experiment B – test accuracy vs. source→speed delay band (samples), seed 17")
    summary_json["expB"] = rowsB
    summary_json["expB_runs"] = [r.row() | {"dataset": d} for d in ("lag_short", "lag_long")
                                 for r in load_results("expB", d)]

    # Experiment C
    dC = load_dataset("rpm_holdout")
    resC = load_results("expC")
    rowsC = exp_rows([r for r in main if r.seed == 17], "standard split") + exp_rows(resC, f"unseen rpm ≥ {RPM_TEST_LO:.0f}")
    core.plot_experiment_bars(rowsC, OUT / "08_expC_unseen_rpm.png",
                              f"Experiment C – sessions with rpm ≥ {RPM_TEST_LO:.0f} held out for test, seed 17")
    summary_json["expC"] = rowsC
    summary_json["expC_runs"] = [r.row() for r in resC]
    summary_json["expC_split"] = {"counts": dC.class_count_table().tolist(),
                                  "sessions": dC.session_count_table().tolist(),
                                  "train_rpm": [float(dC.rpm[dC.idx['train']].min()), float(dC.rpm[dC.idx['train']].max())],
                                  "test_rpm": [float(dC.rpm[dC.idx['test']].min()), float(dC.rpm[dC.idx['test']].max())],
                                  "checks": [[ok, m] for ok, m in dC.checks]}
    _plot_rpm_split(dC, OUT / "08b_expC_rpm_split.png")

    for t in ("expA", "expB", "expC"):
        write_csv(OUT / f"{t}_results.csv", [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
                                              for r in summary_json[t]])
    (OUT / "results_summary.json").write_text(json.dumps(summary_json, indent=2, default=float))
    print("figures + tables written to", OUT)


def _plot_rpm_split(d, path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for s, col in zip(core.SPLITS, [core.THEME["accent"], core.THEME["accent2"], core.THEME["bad"]]):
        rp = np.unique(np.c_[d.session_id[d.idx[s]], d.rpm[d.idx[s]]], axis=0)[:, 1]
        ax.hist(rp, bins=np.linspace(900, 2400, 31), color=col, alpha=0.8, label=f"{s} ({len(rp)} sessions)")
    ax.axvline(RPM_TEST_LO, color=core.THEME["text"], ls="--", lw=1)
    ax.set_xlabel("nominal rpm of session (metadata only, never a model input)"); ax.set_ylabel("sessions")
    ax.set_title("Experiment C – session-level split by operating speed"); ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--workers", type=int, default=4); t.add_argument("--epochs", type=int, default=60)
    sub.add_parser("figures")
    a = ap.parse_args()
    {"train": cmd_train, "figures": cmd_figures}[a.cmd](a)
