"""
MLP Flight-Mode Recognition - Part (c) GUI
-------------------------------------------
Run:   pip install numpy matplotlib      (tkinter ships with the Windows Python installer)
       python mlp_flight_mode_gui.py

Features
  * Hidden layers (0-4) and neurons per layer are editable at run time; any change retrains.
  * Handout protocol: flight-level 70/15/15 split, train-only standardisation, ReLU hidden layers,
    logits-based BCE, Adam, mini-batch 64, weight decay, early stopping on validation loss,
    best-validation-epoch checkpoint restored.
  * Tabs: learning curves + network diagram, (phi, r) decision slice, test results
    (confusion matrix, ROC, class-wise P/R/F1), minimum-architecture search.
  * Data: built-in synthetic flights, or File > Load CSV with columns
    flight_id, x, y, z, vx, vy, vz, phi, theta, psi, p, q, r, label   (label 0 = STRAIGHT, 1 = GENTLE TURN).
"""
import csv
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

FEATURES = ["x", "y", "z", "vx", "vy", "vz", "phi", "theta", "psi", "p", "q", "r"]
PHI, R = 6, 11  # column indices used by the decision slice


# ----------------------------------------------------------------------------- data
def make_synthetic(seed=7):
    """50 flights x 60 samples. STRAIGHT: r near 0. TURN: |r| large, sign random (left/right)."""
    rng = np.random.default_rng(seed)
    n = 50 * 60
    X = rng.normal(size=(n, 12)) * np.array([5, 5, 1, 1, 1, .3, .5, .1, 1.5, .2, .2, 1.0])
    fid = np.repeat(np.arange(50), 60)
    y = (rng.random(n) < .5).astype(int)
    sign = rng.choice([-1, 1], n)
    turn_r = sign * (.06 + np.abs(rng.normal(size=n)) * .04)
    X[:, R] = np.where(y == 1, turn_r, rng.normal(size=n) * .02) + rng.normal(size=n) * .01
    return X, y, fid


def load_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {k.strip().lower(): k for k in rows[0]}
    missing = [c for c in FEATURES + ["flight_id", "label"] if c.lower() not in cols]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    X = np.array([[float(r[cols[f]]) for f in FEATURES] for r in rows])
    y = np.array([int(float(r[cols["label"]])) for r in rows])
    fid = np.array([r[cols["flight_id"]] for r in rows])
    return X, y, fid


# ----------------------------------------------------------------------------- model
class MLP:
    """12 -> [h1 -> h2 ...] -> 1 logit, ReLU hidden layers, Adam."""

    def __init__(self, hidden, seed):
        rng = np.random.default_rng(seed)
        sizes = [12, *hidden, 1]
        self.W = [rng.normal(size=(a, b)) * np.sqrt(2 / a) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(c) for c in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, X):
        acts, a = [X], X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            a = np.maximum(z, 0) if i < len(self.W) - 1 else z
            acts.append(a)
        return acts

    def logits(self, X):
        return self.forward(X)[-1][:, 0]

    def step(self, X, y, lr, wd):
        acts = self.forward(X)
        p = 1 / (1 + np.exp(-acts[-1][:, 0]))
        d = ((p - y) / len(X))[:, None]                    # dBCE/dlogit
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ d + wd * self.W[i]
            gb[i] = d.sum(0)
            if i > 0:
                d = (d @ self.W[i].T) * (acts[i] > 0)      # ReLU derivative
        self.t += 1
        for k, (param, g) in enumerate(zip(self.W + self.b, gW + gb)):
            self.m[k] = .9 * self.m[k] + .1 * g
            self.v[k] = .999 * self.v[k] + .001 * g * g
            mh, vh = self.m[k] / (1 - .9 ** self.t), self.v[k] / (1 - .999 ** self.t)
            param -= lr * mh / (np.sqrt(vh) + 1e-8)        # in place

    def get_state(self):
        return [p.copy() for p in self.W + self.b]

    def set_state(self, state):
        for p, q in zip(self.W + self.b, state):
            p[...] = q

    def n_params(self):
        return sum(p.size for p in self.W + self.b)


def bce(z, y):
    return float(np.mean(np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def auc_score(s, y):
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = np.empty(len(allv))
    ranks[allv.argsort()] = np.arange(1, len(allv) + 1)
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def roc_curve(z, y):
    o = np.argsort(-z)
    ys = y[o]
    tps, fps = np.cumsum(ys), np.cumsum(1 - ys)
    return np.r_[0, fps / max(fps[-1], 1)], np.r_[0, tps / max(tps[-1], 1)]


def metrics(net, D, key):
    X, y = D[key]
    z = net.logits(X)
    pred = (z >= 0).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())

    def prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        r = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    return dict(loss=bce(z, y), acc=(tp + tn) / len(y), auc=auc_score(z, y),
                cm=np.array([[tn, fp], [fn, tp]]), turn=prf(tp, fp, fn), straight=prf(tn, fn, fp), z=z, y=y)


class Trainer:
    """One training run following the handout: early stopping on validation loss, restore best epoch."""

    def __init__(self, hidden, D, lr=1e-3, wd=1e-4, batch=64, patience=20, max_epochs=300, seed=0):
        self.hidden, self.D = list(hidden), D
        self.lr, self.wd, self.batch, self.patience, self.max_epochs = lr, wd, batch, patience, max_epochs
        self.net, self.rng = MLP(hidden, seed), np.random.default_rng(seed + 1)
        self.tr, self.va = [], []
        self.best, self.best_ep, self.best_state, self.bad, self.done = np.inf, 0, None, 0, False

    def epoch(self):
        X, y = self.D["tr"]
        idx = self.rng.permutation(len(X))
        for s in range(0, len(X), self.batch):
            b = idx[s:s + self.batch]
            self.net.step(X[b], y[b], self.lr, self.wd)
        self.tr.append(bce(self.net.logits(X), y))
        Xv, yv = self.D["va"]
        vl = bce(self.net.logits(Xv), yv)
        self.va.append(vl)
        if vl < self.best:
            self.best, self.best_ep, self.best_state, self.bad = vl, len(self.va) - 1, self.net.get_state(), 0
        else:
            self.bad += 1
        if self.bad >= self.patience or len(self.va) >= self.max_epochs:
            self.finish()

    def finish(self):
        if self.best_state is not None:
            self.net.set_state(self.best_state)
        self.done = True


# ----------------------------------------------------------------------------- GUI
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MLP Flight-Mode Classifier - Part (c)")
        self.geometry("1320x820")
        self.layer_vars = [tk.IntVar(value=2)]
        self.p = {k: tk.StringVar(value=v) for k, v in
                  dict(lr="0.001", wd="0.0001", batch="64", patience="20", epochs="300", seed="0").items()}
        self.run = None
        self.job = self.sched = None
        self.search_out, self.search_queue = [], []
        self.build_menu()
        self.build_ui()
        self.set_data(*make_synthetic(), "Synthetic flights (50 x 60 samples)", shuffle=False)
        self.start()

    # ---- layout
    def build_menu(self):
        m = tk.Menu(self)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Load CSV...", command=self.pick_csv)
        f.add_command(label="Use synthetic data", command=lambda: self.use_data(*make_synthetic(),
                      "Synthetic flights (50 x 60 samples)", False))
        f.add_separator()
        f.add_command(label="Quit", command=self.destroy)
        m.add_cascade(label="File", menu=f)
        self.config(menu=m)

    def build_ui(self):
        left = ttk.Frame(self, padding=8)
        left.pack(side="left", fill="y")
        self.data_lbl = tk.StringVar()
        box = ttk.LabelFrame(left, text="Data", padding=6)
        box.pack(fill="x")
        ttk.Label(box, textvariable=self.data_lbl, wraplength=250, justify="left").pack(anchor="w")

        arch = ttk.LabelFrame(left, text="Architecture (12 inputs -> hidden ReLU -> 1 logit)", padding=6)
        arch.pack(fill="x", pady=8)
        self.layer_box = ttk.Frame(arch)
        self.layer_box.pack(fill="x")
        row = ttk.Frame(arch)
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="+ layer", command=self.add_layer).pack(side="left")
        ttk.Button(row, text="- layer", command=self.remove_layer).pack(side="left", padx=4)
        self.param_lbl = tk.StringVar()
        ttk.Label(arch, textvariable=self.param_lbl).pack(anchor="w", pady=(6, 0))
        self.build_layer_rows()

        tr = ttk.LabelFrame(left, text="Training", padding=6)
        tr.pack(fill="x")
        for i, (label, key) in enumerate([("Learning rate", "lr"), ("Weight decay", "wd"), ("Batch size", "batch"),
                                          ("Patience", "patience"), ("Max epochs", "epochs"), ("Seed", "seed")]):
            ttk.Label(tr, text=label).grid(row=i, column=0, sticky="w", pady=2)
            e = ttk.Entry(tr, textvariable=self.p[key], width=10)
            e.grid(row=i, column=1, padx=6)
            e.bind("<Return>", lambda _e: self.start())
        row = ttk.Frame(tr)
        row.grid(row=6, column=0, columnspan=2, pady=(8, 0), sticky="w")
        ttk.Button(row, text="Train", command=self.start).pack(side="left")
        ttk.Button(row, text="Stop (keep best)", command=self.stop).pack(side="left", padx=4)
        self.status = tk.StringVar(value="")
        ttk.Label(left, textvariable=self.status, wraplength=270, justify="left").pack(anchor="w", pady=8)

        self.nb = ttk.Notebook(self)
        self.nb.pack(side="left", fill="both", expand=True, padx=(0, 8), pady=8)
        self.fig_tr, self.cv_tr = self.fig_tab("Training")
        self.ax_curve, self.ax_net = self.fig_tr.subplots(2, 1, gridspec_kw={"height_ratios": [3, 2]})
        self.fig_sl, self.cv_sl = self.fig_tab("Decision slice (phi, r)")
        self.ax_sl = self.fig_sl.subplots()
        res = ttk.Frame(self.nb)
        self.nb.add(res, text="Test results")
        self.fig_rs = Figure(figsize=(8, 3.2), dpi=100, tight_layout=True)
        self.ax_cm, self.ax_roc = self.fig_rs.subplots(1, 2)
        self.cv_rs = FigureCanvasTkAgg(self.fig_rs, res)
        self.cv_rs.get_tk_widget().pack(fill="x")
        self.txt = tk.Text(res, height=14, font=("Consolas", 10))
        self.txt.pack(fill="both", expand=True, pady=6)
        self.build_search_tab()

    def fig_tab(self, title):
        fr = ttk.Frame(self.nb)
        self.nb.add(fr, text=title)
        fig = Figure(figsize=(8, 6), dpi=100, tight_layout=True)
        cv = FigureCanvasTkAgg(fig, fr)
        cv.get_tk_widget().pack(fill="both", expand=True)
        return fig, cv

    def build_search_tab(self):
        fr = ttk.Frame(self.nb, padding=8)
        self.nb.add(fr, text="Minimum architecture")
        ttk.Label(fr, text="Candidates (comma separated, hidden sizes joined by '-', 0 = no hidden layer):").pack(anchor="w")
        self.cand = tk.StringVar(value="0, 1, 2, 3, 4, 8, 16, 2-2, 4-4, 16-16")
        ttk.Entry(fr, textvariable=self.cand).pack(fill="x", pady=4)
        row = ttk.Frame(fr)
        row.pack(fill="x")
        ttk.Label(row, text="Tolerance on val accuracy (%):").pack(side="left")
        self.tol = tk.StringVar(value="1.0")
        ttk.Entry(row, textvariable=self.tol, width=6).pack(side="left", padx=6)
        self.sw_btn = ttk.Button(row, text="Run search", command=self.run_search)
        self.sw_btn.pack(side="left")
        self.sw_lbl = tk.StringVar(value="Smallest network whose validation accuracy is within tolerance of the best. "
                                         "Selection uses validation only. Double-click a row to load it.")
        ttk.Label(fr, textvariable=self.sw_lbl, wraplength=800, justify="left").pack(anchor="w", pady=6)
        cols = ("arch", "params", "val_acc", "val_bce", "test_acc", "epoch")
        self.tree = ttk.Treeview(fr, columns=cols, show="headings", height=14)
        for c, t, w in zip(cols, ("Hidden layers", "Params", "Val acc", "Val BCE", "Test acc", "Best epoch"),
                           (170, 80, 90, 90, 90, 90)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center")
        self.tree.tag_configure("min", background="#cfe9d6")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<Double-1>", self.load_row)

    # ---- layer editor
    def build_layer_rows(self):
        for w in self.layer_box.winfo_children():
            w.destroy()
        if not self.layer_vars:
            ttk.Label(self.layer_box, text="No hidden layer (logistic-regression model class)").pack(anchor="w")
        for i, v in enumerate(self.layer_vars):
            r = ttk.Frame(self.layer_box)
            r.pack(fill="x", pady=1)
            ttk.Label(r, text=f"Hidden {i + 1} neurons", width=16).pack(side="left")
            sp = ttk.Spinbox(r, from_=1, to=64, width=5, textvariable=v, command=self.schedule)
            sp.pack(side="left")
            sp.bind("<Return>", lambda _e: self.schedule())
            sp.bind("<FocusOut>", lambda _e: self.schedule())

    def add_layer(self):
        if len(self.layer_vars) < 4:
            last = self.layer_vars[-1].get() if self.layer_vars else 2
            self.layer_vars.append(tk.IntVar(value=last))
            self.build_layer_rows()
            self.schedule()

    def remove_layer(self):
        if self.layer_vars:
            self.layer_vars.pop()
            self.build_layer_rows()
            self.schedule()

    def read_hidden(self):
        out = []
        for v in self.layer_vars:
            try:
                out.append(max(1, min(64, int(v.get()))))
            except (tk.TclError, ValueError):
                out.append(1)
        return out

    def schedule(self):  # debounce: retrain 400 ms after the last edit
        if self.sched:
            self.after_cancel(self.sched)
        self.sched = self.after(400, self.start)

    # ---- data
    def pick_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if path:
            try:
                X, y, fid = load_csv(path)
                self.use_data(X, y, fid, path.split("/")[-1].split("\\")[-1], True)
            except Exception as e:
                messagebox.showerror("Load CSV", str(e))

    def use_data(self, X, y, fid, source, shuffle):
        self.set_data(X, y, fid, source, shuffle)
        self.start()

    def set_data(self, X, y, fid, source, shuffle):
        ids, inv = np.unique(fid, return_inverse=True)
        n = len(ids)
        order = np.random.default_rng(1).permutation(n) if shuffle else np.arange(n)
        ntr, nva = int(.7 * n), int(.15 * n)
        role = np.empty(n, int)
        role[order[:ntr]], role[order[ntr:ntr + nva]], role[order[ntr + nva:]] = 0, 1, 2
        r = role[inv]
        self.mu = X[r == 0].mean(0)
        self.sd = X[r == 0].std(0)
        self.sd[self.sd == 0] = 1.0                          # handout: scale = 1 if std is 0
        Z = (X - self.mu) / self.sd                          # train-only statistics
        self.D = {k: (Z[r == i], y[r == i]) for i, k in enumerate(("tr", "va", "te"))}
        self.Xte_raw = X[r == 2]
        self.Xtr_raw = X[r == 0]
        sets = [set(fid[r == i]) for i in range(3)]
        disjoint = not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
        self.data_lbl.set(f"{source}\nflights train/val/test: {ntr}/{nva}/{n - ntr - nva}   "
                          f"rows: {len(self.D['tr'][0])}/{len(self.D['va'][0])}/{len(self.D['te'][0])}\n"
                          f"flight IDs disjoint: {disjoint}")

    # ---- training loop
    def cancel_jobs(self):
        for name in ("job", "sched"):
            j = getattr(self, name)
            if j:
                self.after_cancel(j)
                setattr(self, name, None)

    def start(self):
        self.cancel_jobs()
        try:
            hp = dict(lr=float(self.p["lr"].get()), wd=float(self.p["wd"].get()), batch=int(self.p["batch"].get()),
                      patience=int(self.p["patience"].get()), max_epochs=int(self.p["epochs"].get()),
                      seed=int(self.p["seed"].get()))
        except ValueError:
            messagebox.showerror("Training settings", "lr, weight decay, batch, patience, epochs and seed must be numbers.")
            return
        self.hp = hp
        self.run = Trainer(self.read_hidden(), self.D, **hp)
        self.param_lbl.set(f"{self.run.net.n_params()} trainable parameters, {len(self.run.hidden) + 1} trainable layers")
        self.draw_net()
        self.loop()

    def stop(self):
        if self.run and not self.run.done:
            self.cancel_jobs()
            self.run.finish()
            self.finish()

    def loop(self):
        r = self.run
        for _ in range(3):
            if r.done:
                break
            r.epoch()
        if r.done:
            self.finish()
            return
        n = len(r.va)
        self.status.set(f"Training... epoch {n}, val BCE {r.va[-1]:.4f} (best {r.best:.4f} at epoch {r.best_ep + 1})")
        if n % 6 == 0:
            self.draw_curves()
        self.job = self.after(1, self.loop)

    def finish(self):
        r = self.run
        mv, mt = metrics(r.net, self.D, "va"), metrics(r.net, self.D, "te")
        self.status.set(f"Done. Stopped at epoch {len(r.va)}, restored best epoch {r.best_ep + 1}.\n"
                        f"Val acc {mv['acc'] * 100:.1f}%   Test acc {mt['acc'] * 100:.1f}%")
        self.draw_curves()
        self.draw_slice()
        self.draw_results()

    # ---- drawing
    def draw_curves(self):
        r, ax = self.run, self.ax_curve
        ax.clear()
        ax.plot(range(1, len(r.tr) + 1), r.tr, label="train BCE")
        ax.plot(range(1, len(r.va) + 1), r.va, label="validation BCE")
        if r.va:
            ax.axvline(r.best_ep + 1, ls="--", c="k", lw=1, label=f"best epoch {r.best_ep + 1}")
        ax.set_xlabel("epoch"); ax.set_ylabel("binary cross-entropy"); ax.legend(); ax.grid(alpha=.3)
        ax.set_title("Hidden layers: " + (" -> ".join(map(str, r.hidden)) if r.hidden else "none (linear)"))
        self.cv_tr.draw_idle()

    def draw_net(self):
        ax = self.ax_net
        ax.clear(); ax.axis("off")
        sizes, cap = [12, *self.run.hidden, 1], 14
        cols = []
        for c, n in enumerate(sizes):
            k = min(n, cap)
            cols.append([(c, (i - (k - 1) / 2) * 0.9) for i in range(k)])
        for c in range(len(sizes) - 1):
            if sizes[c] * sizes[c + 1] <= 600:
                for a in cols[c]:
                    for b in cols[c + 1]:
                        ax.plot([a[0], b[0]], [a[1], b[1]], c="#c9d1cd", lw=.5, zorder=1)
        for c, col in enumerate(cols):
            color = "#2f6fb0" if c == 0 else "#d9731f" if c == len(cols) - 1 else "#0f6b5c"
            ax.scatter([p[0] for p in col], [p[1] for p in col], s=55, c=color, zorder=2)
            ax.text(c, -8.2, f"{sizes[c]}" + ("+" if sizes[c] > cap else ""), ha="center", fontsize=9)
        ax.set_ylim(-9, 7)
        self.cv_tr.draw_idle()

    def draw_slice(self):
        ax, N = self.ax_sl, 90
        ax.clear()
        phi = np.linspace(self.Xtr_raw[:, PHI].min(), self.Xtr_raw[:, PHI].max(), N)
        rr = np.linspace(self.Xtr_raw[:, R].min(), self.Xtr_raw[:, R].max(), N)
        P, Rg = np.meshgrid(phi, rr)
        G = np.zeros((N * N, 12))                            # other ten inputs at training mean (= 0 standardised)
        G[:, PHI] = (P.ravel() - self.mu[PHI]) / self.sd[PHI]
        G[:, R] = (Rg.ravel() - self.mu[R]) / self.sd[R]
        prob = (1 / (1 + np.exp(-self.run.net.logits(G)))).reshape(N, N)
        im = ax.pcolormesh(P, Rg, prob, cmap="coolwarm", vmin=0, vmax=1, shading="auto", alpha=.8)
        ax.contour(P, Rg, prob, levels=[.5], colors="k", linewidths=1.2)
        yte = self.D["te"][1]
        ax.scatter(self.Xte_raw[yte == 0, PHI], self.Xte_raw[yte == 0, R], s=8, c="#1f4e8c", edgecolors="w", lw=.3, label="STRAIGHT (test)")
        ax.scatter(self.Xte_raw[yte == 1, PHI], self.Xte_raw[yte == 1, R], s=8, c="#c1561a", edgecolors="w", lw=.3, label="GENTLE TURN (test)")
        ax.set_xlabel("phi (roll angle)"); ax.set_ylabel("r (yaw rate)")
        ax.set_title("P(GENTLE TURN) slice, other 10 inputs at training mean; black line = 0.5")
        ax.legend(loc="upper right", fontsize=8)
        if not hasattr(self, "cb"):
            self.cb = self.fig_sl.colorbar(im, ax=ax)
        else:
            self.cb.update_normal(im)
        self.cv_sl.draw_idle()

    def draw_results(self):
        mt = metrics(self.run.net, self.D, "te")
        ax = self.ax_cm
        ax.clear()
        ax.imshow(mt["cm"], cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, mt["cm"][i, j], ha="center", va="center", fontsize=14,
                        color="w" if mt["cm"][i, j] > mt["cm"].max() / 2 else "k")
        ax.set_xticks([0, 1], ["STRAIGHT", "TURN"]); ax.set_yticks([0, 1], ["STRAIGHT", "TURN"])
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Test confusion matrix (GENTLE TURN = 1)")
        ax = self.ax_roc
        ax.clear()
        fpr, tpr = roc_curve(mt["z"], mt["y"])
        ax.plot(fpr, tpr, label=f"AUC = {mt['auc']:.3f}"); ax.plot([0, 1], [0, 1], "k--", lw=.8)
        ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate"); ax.set_title("Test ROC"); ax.legend()
        self.cv_rs.draw_idle()
        lines = [f"{'split':<12}{'acc':>8}{'AUC':>8}{'BCE':>8}"]
        for k, nm in (("tr", "train"), ("va", "validation"), ("te", "test")):
            m = metrics(self.run.net, self.D, k)
            lines.append(f"{nm:<12}{m['acc'] * 100:>7.1f}%{m['auc']:>8.3f}{m['loss']:>8.3f}")
        lines += ["", f"{'test class':<14}{'precision':>10}{'recall':>9}{'F1':>8}"]
        for nm, key in (("STRAIGHT", "straight"), ("GENTLE TURN", "turn")):
            p, rc, f1 = mt[key]
            lines.append(f"{nm:<14}{p:>10.3f}{rc:>9.3f}{f1:>8.3f}")
        lines += ["", "Settings: " + f"hidden={self.run.hidden or 'none'}, ReLU, Adam, lr={self.hp['lr']}, batch={self.hp['batch']}, "
                  f"weight decay={self.hp['wd']}, patience={self.hp['patience']}, seed={self.hp['seed']}"]
        self.txt.delete("1.0", "end")
        self.txt.insert("end", "\n".join(lines))

    # ---- minimum architecture search
    def run_search(self):
        try:
            cands = []
            for tok in self.cand.get().split(","):
                tok = tok.strip()
                if tok:
                    cands.append([] if tok == "0" else [int(v) for v in tok.split("-")])
            tol = float(self.tol.get()) / 100
        except ValueError:
            messagebox.showerror("Search", "Use e.g.  0, 1, 2, 4-4, 16-16  and a numeric tolerance.")
            return
        self.cancel_jobs()
        self.tree.delete(*self.tree.get_children())
        self.search_out, self.search_queue, self.search_tol, self.search_total = [], cands, tol, len(cands)
        self.sw_btn.state(["disabled"])
        self.next_search()

    def next_search(self):
        if not self.search_queue:
            return self.end_search()
        h = self.search_queue.pop(0)
        self.sw_lbl.set(f"Training candidate {self.search_total - len(self.search_queue)}/{self.search_total}: {h or 'none'} ...")
        self.update_idletasks()
        t = Trainer(h, self.D, **self.hp)
        while not t.done:
            t.epoch()
        mv, mt = metrics(t.net, self.D, "va"), metrics(t.net, self.D, "te")
        self.search_out.append(dict(h=h, p=t.net.n_params(), va=mv, te=mt, ep=t.best_ep + 1))
        self.tree.insert("", "end", iid=str(len(self.search_out) - 1), values=(
            " -> ".join(map(str, h)) if h else "none (linear)", t.net.n_params(), f"{mv['acc'] * 100:.1f}%",
            f"{mv['loss']:.3f}", f"{mt['acc'] * 100:.1f}%", t.best_ep + 1))
        self.after(10, self.next_search)

    def end_search(self):
        out = self.search_out
        best = max(o["va"]["acc"] for o in out)
        ok = min((o for o in out if o["va"]["acc"] >= best - self.search_tol), key=lambda o: o["p"])
        self.tree.item(str(out.index(ok)), tags=("min",))
        self.sw_lbl.set(f"Minimum: {' -> '.join(map(str, ok['h'])) if ok['h'] else 'no hidden layer'} "
                        f"({ok['p']} parameters), validation accuracy {ok['va']['acc'] * 100:.1f}% "
                        f"(best {best * 100:.1f}%). Double-click a row to load it.")
        self.sw_btn.state(["!disabled"])

    def load_row(self, _e):
        sel = self.tree.selection()
        if sel:
            h = self.search_out[int(sel[0])]["h"]
            self.layer_vars = [tk.IntVar(value=v) for v in h]
            self.build_layer_rows()
            self.start()
            self.nb.select(0)


if __name__ == "__main__":
    App().mainloop()