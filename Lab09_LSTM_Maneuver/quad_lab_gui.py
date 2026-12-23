"""
quad_lab_gui.py
===============
QUADLAB — desktop studio for the Option-1 Intelligent Systems lab
"Temporal Maneuver Recognition and Tracking of a Quadcopter Using an LSTM".

Run (GUI):   python quad_lab_gui.py  [sequences.csv] [raw_flights.csv]
Run (CLI):   python quad_lab_gui.py --cli --out results [--mlp-hidden 32] [--flat-hidden 64]
                                    [--lstm-hidden 32] [--lstm-layers 1] [--min-search 0,1,2,4,8,16,32,64 --target 0.9]

Requires: PySide6, torch, numpy, pandas, scikit-learn, matplotlib   (see requirements.txt)
See README.md for a section-by-section explanation of the code and of every screen.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


# ──────────────────────────────────────────────────────────────────────────────
# [CLI] Headless mode (no Qt import at all)
# ──────────────────────────────────────────────────────────────────────────────
def run_cli(argv):
    import quad_lab_core as core
    ap = argparse.ArgumentParser(description="QUADLAB headless pipeline")
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--seq", default=None, help="quadcopter_option1_sequences.csv")
    ap.add_argument("--raw", default=None, help="quadcopter_option1_raw_flights.csv (optional)")
    ap.add_argument("--out", default="quadlab_results")
    ap.add_argument("--models", default="mlp,flat,lstm")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mlp-hidden", default="32", help="neurons per hidden layer, e.g. '32' or '64,32'")
    ap.add_argument("--flat-hidden", default="64", help="neurons per hidden layer of the flattened MLP")
    ap.add_argument("--lstm-hidden", type=int, default=32)
    ap.add_argument("--lstm-layers", type=int, default=1)
    ap.add_argument("--min-search", default="", help="hidden sizes to sweep, e.g. '0,1,2,4,8,16,32,64'")
    ap.add_argument("--target", type=float, default=0.90, help="validation accuracy the minimum network must reach")
    ap.add_argument("--repeats", type=int, default=1, help="train each model with N seeds → mean ± sd error bars")
    a = ap.parse_args(argv)
    seq, raw = a.seq, a.raw
    if not seq:
        seq, raw2 = core.autodetect_files([os.getcwd(), HERE])
        raw = raw or raw2
    if not seq:
        sys.exit("Could not find the sequences CSV — pass --seq path")
    data = core.load_lab_data(seq, raw)
    print("\n".join(("✓ " if ok else "✗ ") + m for ok, m in data.checks))
    print(data.class_count_table(), "\n")
    cfg = core.TrainConfig(seed=a.seed, mlp_hidden=core.parse_hidden(a.mlp_hidden),
                           flat_hidden=core.parse_hidden(a.flat_hidden), lstm_hidden=a.lstm_hidden,
                           lstm_layers=a.lstm_layers, repeats=max(1, a.repeats))
    kinds = [m.strip() for m in a.models.split(",") if m.strip()]
    results, evals = {}, {}
    for k in kinds:
        def on_epoch(kind, ep, m):
            print(f"  [{kind:4s}] epoch {ep:2d}  train {m['train_loss']:.4f}  val {m['val_loss']:.4f}  "
                  f"val_acc {m['val_acc']:.3f}  best@{m['best_epoch']}  {m['epoch_time'] * 1000:.0f} ms")
        print(f"Training {core.MODEL_LABELS[k]}  [{core.arch_string(k, cfg)} · {core.count_params(k, cfg):,} params]")
        runs, secs = [], []
        for rep in range(cfg.repeats):
            cr = core.replace(cfg, seed=cfg.seed + rep)
            rr = core.train_model(k, data, cr, on_epoch if rep == 0 else None)
            probs, rr.infer_ms = core.timed_predict(rr.model, data.X["test"])
            ee = core.evaluate(data.y["test"], probs)
            runs.append(ee)
            secs.append(rr.seconds)
            if rep == 0:
                r, e = rr, ee
            if cfg.repeats > 1:
                print(f"    seed {cr.seed}: acc {ee['accuracy']:.4f}  macro-F1 {ee['macro_f1']:.4f}  {rr.seconds:.2f}s")
        if cfg.repeats > 1:
            core.attach_seed_runs(e, runs, secs)
            r.seed_seconds = secs
        results[k] = r
        evals[k] = e
        print(f"  → {r.seconds:.2f} s training ({r.epochs_run} epochs, {r.sec_per_epoch * 1000:.0f} ms/epoch)\n"
              f"  → TEST acc {core.format_with_error(e, 'accuracy')}  macro-F1 {core.format_with_error(e, 'macro_f1')}"
              f"  macro-P {e['macro_precision']:.4f}  macro-R {e['macro_recall']:.4f}\n{e['per_class'].round(3)}\n{e['cm']}\n")
    rows = None
    if a.min_search:
        sizes = [int(v) for v in a.min_search.split(",") if v.strip()]
        print(f"Minimum-network search over sizes {sizes} (target val acc ≥ {a.target:.0%})")
        rows = core.min_network_search(kinds, data, cfg, sizes, on_row=lambda r: print(
            f"  {r['kind']:4s} size {r['size']:4d}  {r['arch']:<22s} {r['params']:>7,} params  "
            f"val {r['val_acc']:.3f}  test {r['test_acc']:.3f}  {r['seconds']:.2f}s"))
        for k, m in core.find_minimum(rows, a.target).items():
            if k in kinds:
                print(f"  MIN {core.MODEL_LABELS[k]}: " + (f"{m['arch']} ({m['params']:,} params)" if m else "not reached"))
    files = core.export_all(a.out, data, results, evals, rows, a.target if rows else None, cfg=cfg)
    print(f"Exported {len(files)} figures + tables to {os.path.abspath(a.out)}")


if __name__ == "__main__" and "--cli" in sys.argv:
    run_cli(sys.argv[1:])
    sys.exit(0)

# ──────────────────────────────────────────────────────────────────────────────
# [GUI-1] Imports, theme (Qt style sheet)
# ──────────────────────────────────────────────────────────────────────────────
os.environ.setdefault("QT_API", "pyside6")
from PySide6.QtCore import QElapsedTimer, QEvent, QObject, QRegularExpression, Qt, QThread, QTimer, Signal, Slot  # noqa: E402
from PySide6.QtGui import QColor, QFont, QGuiApplication, QRegularExpressionValidator  # noqa: E402
from PySide6.QtWidgets import (QAbstractItemView, QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox,  # noqa: E402
                               QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
                               QSlider, QSpinBox, QSplitter, QStackedWidget, QTableWidget,
                               QTableWidgetItem, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

import importlib.util  # noqa: E402

import numpy as np  # noqa: E402

import quad_lab_core as core  # noqa: E402

TORCH_OK = importlib.util.find_spec("torch") is not None
T = core.THEME

QSS = f"""
* {{ font-family: 'Segoe UI', 'Inter', 'SF Pro Text', 'Helvetica Neue', Arial; font-size: 13px; color: {T['text']}; }}
#root {{ background: {T['bg']}; }}
QToolTip {{ background: {T['card']}; color: {T['text']}; border: 1px solid {T['grid']}; padding: 6px; border-radius: 6px; }}
#sidebar {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1, stop:0 #0f1834, stop:1 #090e1d); border-right: 1px solid #1b2547; }}
#brand {{ font-size: 21px; font-weight: 800; letter-spacing: 3px; }}
#brandSub {{ color: {T['muted']}; font-size: 11px; letter-spacing: 1px; }}
#navBtn {{ text-align: left; padding: 11px 16px; border-radius: 10px; background: transparent; color: {T['muted']};
          font-size: 14px; border: none; border-left: 3px solid transparent; }}
#navBtn:hover {{ background: #141d36; color: {T['text']}; }}
#navBtn:checked {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 rgba(56,189,248,0.24), stop:1 rgba(167,139,250,0.06));
                  color: #ffffff; border-left: 3px solid {T['accent']}; font-weight: 600; }}
#card {{ background: {T['card']}; border: 1px solid {T['grid']}; border-radius: 14px; }}
#heroCard {{ border: 1px solid #2b3d78; border-radius: 18px;
            background: qlineargradient(x1:0,y1:0,x2:1,y2:1, stop:0 #13234d, stop:0.55 #151a3d, stop:1 #24154a); }}
#cardTitle {{ font-size: 15px; font-weight: 700; }}
#muted {{ color: {T['muted']}; }}
#h1 {{ font-size: 28px; font-weight: 800; }}
#pageTitle {{ font-size: 22px; font-weight: 800; }}
#statValue {{ font-size: 26px; font-weight: 800; }}
#statLabel {{ color: {T['muted']}; font-size: 11px; letter-spacing: 1px; font-weight: 600; }}
#mono {{ font-family: 'Cascadia Code', 'JetBrains Mono', Consolas, 'DejaVu Sans Mono', monospace; font-size: 12px; }}
QPushButton {{ background: #1a2546; border: 1px solid #2a3a6b; border-radius: 9px; padding: 8px 16px; font-weight: 600; }}
QPushButton:hover {{ background: #22305a; border-color: #3b4f8f; }}
QPushButton:pressed {{ background: #1a2546; }}
QPushButton:disabled {{ color: #55608a; background: #121a31; border-color: #1c2747; }}
#primary {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #0ea5e9, stop:1 #8b5cf6); border: none; color: white; padding: 10px 20px; }}
#primary:hover {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #38bdf8, stop:1 #a78bfa); }}
#primary:disabled {{ background: #1c2747; color: #55608a; }}
#danger {{ background: rgba(251,113,133,0.12); border: 1px solid #fb7185; color: #fecdd3; }}
#danger:hover {{ background: rgba(251,113,133,0.25); }}
#ghost {{ background: transparent; border: 1px solid {T['grid']}; padding: 5px 11px; font-size: 12px; color: {T['muted']}; }}
#ghost:hover {{ color: {T['text']}; border-color: {T['accent']}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: #0f1730; border: 1px solid #2a3a6b; border-radius: 8px;
    padding: 6px 10px; selection-background-color: {T['accent']}; min-height: 20px; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {T['accent']}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {T['card']}; border: 1px solid #2a3a6b; selection-background-color: #1e3a8a; outline: none; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}
QTableWidget {{ background: #0f1730; gridline-color: #1c2747; border: 1px solid {T['grid']}; border-radius: 10px;
    alternate-background-color: #121b36; selection-background-color: #1e3a8a; }}
QTableWidget::item {{ padding: 4px 8px; }}
QHeaderView::section {{ background: {T['card']}; color: {T['muted']}; border: none; border-bottom: 1px solid {T['grid']};
    padding: 7px; font-weight: 700; font-size: 12px; }}
QTableCornerButton::section {{ background: {T['card']}; border: none; }}
QProgressBar {{ background: #0f1730; border: 1px solid {T['grid']}; border-radius: 8px; min-height: 16px; text-align: center;
    color: {T['text']}; font-size: 11px; font-weight: 700; }}
QProgressBar::chunk {{ border-radius: 7px; background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #0ea5e9, stop:1 #a78bfa); }}
QPlainTextEdit, QTextBrowser {{ background: #0a1020; border: 1px solid {T['grid']}; border-radius: 10px; padding: 10px; }}
QTabWidget::pane {{ border: none; top: -1px; }}
QTabBar::tab {{ background: transparent; color: {T['muted']}; padding: 9px 18px; margin-right: 4px;
    border-bottom: 2px solid transparent; font-weight: 700; }}
QTabBar::tab:selected {{ color: {T['text']}; border-bottom: 2px solid {T['accent']}; }}
QTabBar::tab:hover {{ color: {T['text']}; }}
QCheckBox {{ spacing: 9px; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 5px; border: 1px solid #3b4f8f; background: #0f1730; }}
QCheckBox::indicator:checked {{ background: {T['accent']}; border-color: {T['accent']}; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #22305a; border-radius: 5px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #33457d; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: #22305a; border-radius: 5px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ height: 0; width: 0; background: none; }}
QSlider::groove:horizontal {{ height: 6px; background: #22305a; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #0ea5e9, stop:1 #a78bfa); border-radius: 3px; }}
QSlider::handle:horizontal {{ background: #e7ecff; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }}
QSplitter::handle {{ background: transparent; }}
QMessageBox {{ background: {T['card']}; }}
"""


# ──────────────────────────────────────────────────────────────────────────────
# [GUI-2] Reusable widgets: Card, PlotCard, StatCard, Pill, table helpers
# ──────────────────────────────────────────────────────────────────────────────
def label(text, obj=None, wrap=False):
    w = QLabel(text)
    if obj:
        w.setObjectName(obj)
    w.setWordWrap(wrap)
    return w


def button(text, obj=None, tip=None):
    b = QPushButton(text)
    if obj:
        b.setObjectName(obj)
    if tip:
        b.setToolTip(tip)
    b.setCursor(Qt.PointingHandCursor)
    return b


class Card(QFrame):
    def __init__(self, title=None, subtitle=None, obj="card"):
        super().__init__()
        self.setObjectName(obj)
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(18, 16, 18, 16)
        self.lay.setSpacing(10)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        if title:
            col = QVBoxLayout()
            col.setSpacing(2)
            col.addWidget(label(title, "cardTitle"))
            if subtitle:
                col.addWidget(label(subtitle, "muted", wrap=True))
            self.header.addLayout(col, 1)
            self.lay.addLayout(self.header)

    def add(self, w, stretch=0):
        (self.lay.addLayout if not isinstance(w, QWidget) else self.lay.addWidget)(w, stretch)
        return w


class PlotCard(Card):
    """Card hosting a themed matplotlib canvas, with optional header controls and PNG export."""

    def __init__(self, title, subtitle=None, height=420, figsize=(10, 4.6)):
        super().__init__(title, subtitle)
        self.fig = Figure(figsize=figsize, dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(height)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setStyleSheet("background: transparent;")
        self._fn = None
        self.save_btn = button("⤓  PNG", "ghost", "Save this figure as a high-resolution PNG")
        self.save_btn.clicked.connect(self.save_png)
        self.header.addWidget(self.save_btn, 0, Qt.AlignTop)
        self.lay.addWidget(self.canvas, 1)
        self._title = title

    def add_control(self, w):
        self.header.insertWidget(self.header.count() - 1, w, 0, Qt.AlignTop)
        return w

    def draw(self, fn):
        self._fn = fn
        try:
            fn(self.fig)
        except Exception as exc:  # never let a plot crash the app
            core._empty(self.fig, f"Plot error: {exc}")
            traceback.print_exc()
        self.canvas.draw_idle()

    def save_png(self):
        name = "".join(c if c.isalnum() else "_" for c in self._title.lower()).strip("_") + ".png"
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", name, "PNG image (*.png)")
        if path:
            self.fig.savefig(path, dpi=180, bbox_inches="tight")


class StatCard(QFrame):
    def __init__(self, caption, value="—", hint="", color=T["accent"]):
        super().__init__()
        self.setObjectName("card")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 16, 0)
        bar = QFrame()
        bar.setFixedWidth(4)
        bar.setStyleSheet(f"background: {color}; border-radius: 2px; margin: 14px 0;")
        lay.addWidget(bar)
        col = QVBoxLayout()
        col.setContentsMargins(12, 14, 0, 14)
        col.setSpacing(2)
        col.addWidget(label(caption.upper(), "statLabel"))
        self.value = label(value, "statValue")
        self.value.setStyleSheet(f"color: {color};")
        col.addWidget(self.value)
        self.hint = label(hint, "muted")
        self.hint.setStyleSheet("font-size: 11px;")
        col.addWidget(self.hint)
        lay.addLayout(col, 1)

    def set(self, value, hint=None):
        self.value.setText(value)
        if hint is not None:
            self.hint.setText(hint)


class Pill(QLabel):
    STYLES = {"idle": ("#1a2546", "#8b98c2"), "ok": ("rgba(52,211,153,0.15)", "#34d399"),
              "busy": ("rgba(56,189,248,0.15)", "#38bdf8"), "warn": ("rgba(251,191,36,0.15)", "#fbbf24"),
              "bad": ("rgba(251,113,133,0.15)", "#fb7185")}

    def __init__(self, text="", kind="idle"):
        super().__init__()
        self.set(text, kind)

    def set(self, text, kind="idle"):
        bg, fg = self.STYLES[kind]
        self.setText(f"●  {text}")
        self.setStyleSheet(f"background: {bg}; color: {fg}; border: 1px solid {fg}; border-radius: 12px;"
                           f" padding: 4px 12px; font-size: 12px; font-weight: 700;")


def scroll_page(widget):
    sa = QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QFrame.NoFrame)
    widget.setObjectName("page")
    widget.setStyleSheet("#page { background: transparent; }")
    sa.viewport().setStyleSheet("background: transparent;")
    sa.setWidget(widget)
    return sa


def make_table(rows=0, cols=0, headers=None, stretch=True):
    t = QTableWidget(rows, cols)
    if headers:
        t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setAlternatingRowColors(True)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setShowGrid(False)
    t.setFocusPolicy(Qt.NoFocus)
    if stretch:
        t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    return t


def set_cell(t, r, c, text, color=None, bold=False, align=Qt.AlignCenter):
    it = QTableWidgetItem(str(text))
    it.setTextAlignment(align | Qt.AlignVCenter)
    if color:
        it.setForeground(QColor(color))
    if bold:
        f = it.font()
        f.setBold(True)
        it.setFont(f)
    t.setItem(r, c, it)


def fit_table_height(t, extra=6):
    h = t.horizontalHeader().height() + sum(t.rowHeight(i) for i in range(t.rowCount())) + extra
    t.setFixedHeight(h)




# ──────────────────────────────────────────────────────────────────────────────
# [GUI-3] Background worker — runs training / search jobs off the UI thread
# ──────────────────────────────────────────────────────────────────────────────
class JobWorker(QObject):
    """Executes job(worker) in a QThread. Jobs talk to the UI only through these signals."""
    progress = Signal(object)   # dict payload: {"type": "model_started" | "epoch" | "model_done" | "row", ...}
    log = Signal(str)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, job):
        super().__init__()
        self.job = job
        self.stop_flag = False

    def stop(self):
        self.stop_flag = True

    @Slot()
    def run(self):
        try:
            import torch
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))  # small nets: fewer threads = less overhead
            self.job(self)
        except core.StopRequested:
            self.log.emit("■ Stopped by user.")
        except Exception:
            self.failed.emit(traceback.format_exc())
        finally:
            self.finished.emit()


class WheelGuard(QObject):
    """Stops the mouse wheel from changing spin boxes / combo boxes while the page is being scrolled.
    A box reacts to the wheel only after it has been clicked (has keyboard focus); otherwise the wheel
    event is passed on to the scroll area, so scrolling never silently changes a training setting."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel and not obj.hasFocus():
            event.ignore()
            return True
        return False


HIDDEN_RE = QRegularExpression(r"^\s*\d{0,4}(\s*,\s*\d{1,4})*\s*$")
PRESETS = {"Lab spec": ((32,), (64,), 32, 1), "Small": ((8,), (16,), 8, 1), "Large": ((128, 64), (256, 128), 64, 1),
           "Deep LSTM": ((32,), (64,), 32, 2)}


# ──────────────────────────────────────────────────────────────────────────────
# [GUI-4] Main window
# ──────────────────────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    PAGES = [("⌂", "Overview"), ("◍", "Explore data"), ("⚙", "Architecture & Train"), ("◇", "Minimum network"),
             ("▦", "Results"), ("⇢", "Tracking"), ("✎", "Report")]

    def __init__(self, seq_path=None, raw_path=None):
        super().__init__()
        self.setWindowTitle("QUADLAB · Temporal Maneuver Recognition")
        self.resize(1500, 960)
        self.data = None
        self.results, self.evals, self.live = {}, {}, {}
        self.run_log, self.search_rows = [], []
        self._run_id = 0
        self._thread = self._worker = None
        self._job = None
        self._clock = QElapsedTimer()
        self._tick = QTimer(self)
        self._tick.setInterval(100)
        self._tick.timeout.connect(self._update_clock)
        self._model_t0 = 0
        self._model_name = ""
        self._rep = 0

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        h.addWidget(self._build_sidebar())

        main = QVBoxLayout()
        main.setContentsMargins(28, 20, 28, 20)
        main.setSpacing(14)
        top = QHBoxLayout()
        self.page_title = label("Overview", "pageTitle")
        top.addWidget(self.page_title)
        top.addStretch(1)
        self.pill_data = Pill("no data", "idle")
        self.pill_models = Pill("0 / 3 models", "idle")
        self.pill_torch = Pill("PyTorch ready" if TORCH_OK else "PyTorch missing", "ok" if TORCH_OK else "bad")
        for p in (self.pill_data, self.pill_models, self.pill_torch):
            top.addWidget(p)
        main.addLayout(top)

        self.stack = QStackedWidget()
        for builder in (self._page_overview, self._page_explore, self._page_train, self._page_search,
                        self._page_results, self._page_tracking, self._page_report):
            self.stack.addWidget(builder())
        main.addWidget(self.stack, 1)
        h.addLayout(main, 1)

        self._wheel_guard = WheelGuard(self)
        for wdg in self.findChildren(QAbstractSpinBox) + self.findChildren(QComboBox):
            wdg.setFocusPolicy(Qt.StrongFocus)
            wdg.installEventFilter(self._wheel_guard)

        self.nav_group.buttons()[0].setChecked(True)
        self._refresh_all_empty()
        self._on_arch_changed()

        s, r = seq_path, raw_path
        if not s:
            s, r2 = core.autodetect_files([os.getcwd(), HERE, os.path.join(HERE, "data")])
            r = r or r2
        if s:
            self.ed_seq.setText(s)
        if r:
            self.ed_raw.setText(r)
        if s:
            QTimer.singleShot(150, self.load_data)

    # ── sidebar ──────────────────────────────────────────────────────────────
    def _build_sidebar(self):
        sb = QFrame()
        sb.setObjectName("sidebar")
        sb.setFixedWidth(250)
        v = QVBoxLayout(sb)
        v.setContentsMargins(16, 26, 16, 20)
        v.setSpacing(4)
        logo = label("◆ QUADLAB", "brand")
        logo.setStyleSheet("color: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #38bdf8, stop:1 #a78bfa);")
        v.addWidget(logo)
        v.addWidget(label("INTELLIGENT SYSTEMS LAB · OPT-1", "brandSub"))
        v.addSpacing(26)
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        for i, (icon, name) in enumerate(self.PAGES):
            b = button(f"{icon}   {name}", "navBtn")
            b.setCheckable(True)
            self.nav_group.addButton(b, i)
            v.addWidget(b)
        self.nav_group.idClicked.connect(self._go)
        v.addStretch(1)
        foot = Card()
        foot.lay.setContentsMargins(12, 10, 12, 10)
        foot.add(label("THREE WAYS TO SEE TIME", "statLabel"))
        for k, t in (("mlp", "MLP · DATUM → OUTPUT"), ("flat", "Flat MLP · 20 DATA → OUTPUT"),
                     ("lstm", "LSTM · SEQUENCE → OUTPUT")):
            lb = label(t)
            lb.setStyleSheet(f"color: {core.MODEL_COLORS[k]}; font-size: 11px; font-weight: 700;")
            foot.add(lb)
        v.addWidget(foot)
        return sb

    def _go(self, i):
        self.stack.setCurrentIndex(i)
        self.page_title.setText(self.PAGES[i][1])
        if self.PAGES[i][1] == "Report":
            self._refresh_report()

    # ═════════════════════════════════════════════════════════════════════════
    # PAGE 1 — Overview: load data, integrity checks, class counts
    # ═════════════════════════════════════════════════════════════════════════
    def _page_overview(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 6, 0)
        v.setSpacing(16)

        hero = Card(obj="heroCard")
        hero.lay.setContentsMargins(26, 22, 26, 22)
        hero.add(label("Temporal Maneuver Recognition & Tracking", "h1"))
        hero.add(label("Does recent motion history reveal what the quadcopter is doing? Compare a current-state MLP "
                       "(DATUM → OUTPUT), a flattened-sequence MLP (20 data stacked → OUTPUT) and an LSTM "
                       "(SEQUENCE OF DATUM → OUTPUT) on complete held-out test flights — then find the smallest "
                       "network that still does the job.", "muted", wrap=True))
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        self.ed_seq = QLineEdit()
        self.ed_seq.setPlaceholderText("quadcopter_option1_sequences.csv   (primary input — required)")
        self.ed_raw = QLineEdit()
        self.ed_raw.setPlaceholderText("quadcopter_option1_raw_flights.csv   (optional — trajectory view)")
        for r, (ed, cap) in enumerate(((self.ed_seq, "Sequences CSV"), (self.ed_raw, "Raw flights CSV"))):
            grid.addWidget(label(cap, "muted"), r, 0)
            grid.addWidget(ed, r, 1)
            b = button("Browse…")
            b.clicked.connect(lambda _=False, e=ed: self._browse(e))
            grid.addWidget(b, r, 2)
        self.btn_load = button("Load dataset  →", "primary")
        self.btn_load.clicked.connect(self.load_data)
        grid.addWidget(self.btn_load, 0, 3, 2, 1)
        hero.add(grid)
        v.addWidget(hero)

        stats = QHBoxLayout()
        stats.setSpacing(14)
        self.st_seq = StatCard("Labelled sequences", "—", "one row = one 2-s window", T["accent"])
        self.st_fl = StatCard("Flights", "—", "flight-level split", T["accent2"])
        self.st_win = StatCard("Window", "20 × 12", "t00 oldest → t19 newest", "#34d399")
        self.st_cls = StatCard("Classes", "5", "balanced", "#fbbf24")
        for s in (self.st_seq, self.st_fl, self.st_win, self.st_cls):
            stats.addWidget(s)
        v.addLayout(stats)

        row = QHBoxLayout()
        row.setSpacing(16)
        left = QVBoxLayout()
        left.setSpacing(16)
        chk = Card("Integrity checks", "Shapes, leakage and scaling verified on load")
        self.lbl_checks = label("Load the dataset to run checks.", "mono", wrap=True)
        self.lbl_checks.setTextFormat(Qt.RichText)
        chk.add(self.lbl_checks)
        left.addWidget(chk)
        cc = Card("Class counts per split", "Fixed flight-level split — never re-partitioned")
        self.tbl_counts = make_table(0, 5, ["Class", "train", "validation", "test", "all"])
        cc.add(self.tbl_counts)
        left.addWidget(cc)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)
        row.addWidget(lw, 5)
        self.pc_counts = PlotCard("Class balance", "Sequences per class and split", 340, (7, 4))
        row.addWidget(self.pc_counts, 6)
        v.addLayout(row)

        legend = Card("Label semantics", "Each label describes the pattern across the whole 20-step window")
        g = QGridLayout()
        desc = ["Small yaw-rate drift around zero; roll stays small.",
                "Yaw-rate magnitude and bank angle increase across the window.",
                "Yaw rate and bank angle stay approximately constant.",
                "Yaw-rate magnitude and bank angle decrease across the window.",
                "Yaw-rate sign reverses once (left↔right reversal)."]
        for i, (n, d) in enumerate(zip(core.CLASS_NAMES, desc)):
            chip = label(f"{i}  {n}")
            chip.setStyleSheet(f"color: {core.CLASS_COLORS[i]}; font-weight: 800; padding: 3px 0;")
            g.addWidget(chip, i, 0)
            g.addWidget(label(d, "muted"), i, 1)
        g.setColumnStretch(1, 1)
        legend.add(g)
        v.addWidget(legend)
        return scroll_page(w)

    def _browse(self, edit):
        path, _ = QFileDialog.getOpenFileName(self, "Select CSV", os.path.dirname(edit.text()) or HERE, "CSV (*.csv)")
        if path:
            edit.setText(path)

    def load_data(self):
        seq, raw = self.ed_seq.text().strip(), self.ed_raw.text().strip() or None
        if not seq or not os.path.exists(seq):
            QMessageBox.warning(self, "QUADLAB", "Please choose the quadcopter_option1_sequences.csv file.")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.data = core.load_lab_data(seq, raw)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Could not load data", str(exc))
            return
        QApplication.restoreOverrideCursor()
        self.results, self.evals, self.live, self.search_rows = {}, {}, {}, []
        d = self.data
        n_fl = d.df.groupby("split")["flight_id"].nunique()
        self.st_seq.set(f"{len(d.df):,}", f"{len(d.y['train'])} / {len(d.y['validation'])} / {len(d.y['test'])}"
                                          "  train / val / test")
        self.st_fl.set(str(d.df["flight_id"].nunique()),
                       f"{n_fl.get('train', 0)} / {n_fl.get('validation', 0)} / {n_fl.get('test', 0)}  train / val / test")
        self.st_cls.set("5", "balanced · " + ", ".join(str(v) for v in d.df["class_id"].value_counts().sort_index()))
        lines = []
        for ok, msg in d.checks:
            col = T["good"] if ok else T["bad"]
            lines.append(f"<span style='color:{col}'>{'✓' if ok else '✗'}</span>&nbsp;&nbsp;{msg}")
        self.lbl_checks.setText("<br>".join(lines))
        t = d.class_count_table()
        self.tbl_counts.setRowCount(len(t))
        for r, (cls, row) in enumerate(t.iterrows()):
            ci = core.CLASS_NAMES.index(cls) if cls in core.CLASS_NAMES else None
            set_cell(self.tbl_counts, r, 0, cls, core.CLASS_COLORS[ci] if ci is not None else T["text"], True,
                     Qt.AlignLeft)
            for c, s in enumerate(["train", "validation", "test", "all"], start=1):
                set_cell(self.tbl_counts, r, c, int(row[s]), bold=(cls == "TOTAL"))
        fit_table_height(self.tbl_counts)
        self.pc_counts.draw(lambda f: core.plot_class_counts(f, d))
        all_ok = all(ok for ok, _ in d.checks)
        self.pill_data.set(f"{os.path.basename(self.ed_seq.text())}", "ok" if all_ok else "warn")

        self.cb_flight.blockSignals(True)
        self.cb_flight.clear()
        if d.raw is not None:
            for fid in sorted(d.raw["flight_id"].unique()):
                sp = d.raw.loc[d.raw["flight_id"] == fid, "split"].iloc[0]
                self.cb_flight.addItem(f"{fid}  ·  {sp}", fid)
            tf = sorted(d.meta["test"]["flight_id"].unique())
            self.cb_flight.setCurrentIndex(max(0, self.cb_flight.findData(tf[0])))
        self.cb_flight.blockSignals(False)
        self.cb_tflight.blockSignals(True)
        self.cb_tflight.clear()
        for fid in sorted(d.meta["test"]["flight_id"].unique()):
            self.cb_tflight.addItem(fid, fid)
        self.cb_tflight.blockSignals(False)
        self._set_busy(None)
        self._refresh_explore()
        self._refresh_all_empty()
        self._update_model_pill()

    # ═════════════════════════════════════════════════════════════════════════
    # PAGE 2 — Explore data: why history matters
    # ═════════════════════════════════════════════════════════════════════════
    def _page_explore(self):
        tabs = QTabWidget()
        self.pc_temporal = PlotCard("Temporal examples per class",
                                    "Roll and yaw rate r across the 20 observations — physical units, before scaling",
                                    470, (13, 5.4))
        self.cb_ex_split = QComboBox()
        self.cb_ex_split.addItems(core.SPLITS)
        self.cb_ex_split.setCurrentText("test")
        self.sp_ex = QSpinBox()
        self.sp_ex.setRange(0, 251)
        self.sp_ex.setPrefix("example #")
        self.pc_temporal.add_control(self.cb_ex_split)
        self.pc_temporal.add_control(self.sp_ex)
        self.cb_ex_split.currentTextChanged.connect(lambda _: self._refresh_explore("temporal"))
        self.sp_ex.valueChanged.connect(lambda _: self._refresh_explore("temporal"))
        tabs.addTab(self._wrap(self.pc_temporal), "Temporal examples")
        self.pc_prof = PlotCard("Why history matters", "Mean |r| over the window: entry rises, steady stays level, "
                                "exit falls, S-turn dips through zero", 470, (11, 5))
        tabs.addTab(self._wrap(self.pc_prof), "|r| profiles")
        self.pc_overlap = PlotCard("Final-snapshot ambiguity", "Final |r| and |roll| overlap across the four turning "
                                   "classes — a current-state model has little to work with", 470, (11, 4.8))
        tabs.addTab(self._wrap(self.pc_overlap), "Final-observation overlap")
        self.pc_raw = PlotCard("Raw flight explorer", "Continuous 10 Hz record incl. 0.5-s TRANSITION bridges "
                               "(not supervised)", 520, (12, 5.6))
        self.cb_flight = QComboBox()
        self.cb_flight.setMinimumWidth(170)
        self.cb_flight.currentIndexChanged.connect(lambda _: self._refresh_explore("raw"))
        self.pc_raw.add_control(self.cb_flight)
        tabs.addTab(self._wrap(self.pc_raw), "Raw flights")
        return tabs

    @staticmethod
    def _wrap(widget):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 12, 6, 0)
        v.addWidget(widget, 1)
        return w

    def _refresh_explore(self, which=None):
        d = self.data
        if d is None:
            return
        if which in (None, "temporal"):
            self.pc_temporal.draw(lambda f: core.plot_temporal_examples(f, d, self.cb_ex_split.currentText(),
                                                                        self.sp_ex.value()))
        if which is None:
            self.pc_prof.draw(lambda f: core.plot_yaw_profiles(f, d, "train"))
            self.pc_overlap.draw(lambda f: core.plot_final_overlap(f, d, "train"))
        if which in (None, "raw"):
            fid = self.cb_flight.currentData()
            self.pc_raw.draw(lambda f: core.plot_raw_flight(f, d.raw, fid))

    # ═════════════════════════════════════════════════════════════════════════
    # PAGE 3 — Architecture & Train: perceptrons per layer, live loss, timing
    # ═════════════════════════════════════════════════════════════════════════
    def _page_train(self):
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(16)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 8, 0)
        lv.setSpacing(14)

        # -- architecture editor -------------------------------------------
        arch = Card("Network architecture", "Neurons (perceptrons) per hidden layer — edit, then train again")
        self.chk_models, self.arch_info = {}, {}
        self.ed_hidden = {}
        for k in core.MODEL_KEYS:
            cb = QCheckBox(core.MODEL_LABELS[k])
            cb.setChecked(True)
            cb.setStyleSheet(f"font-weight: 800; color: {core.MODEL_COLORS[k]};")
            self.chk_models[k] = cb
            arch.add(cb)
            row = QHBoxLayout()
            row.setSpacing(8)
            if k in ("mlp", "flat"):
                ed = QLineEdit(core.hidden_text(core.LAB_SPEC.mlp_hidden if k == "mlp" else core.LAB_SPEC.flat_hidden))
                ed.setValidator(QRegularExpressionValidator(HIDDEN_RE, ed))
                ed.setToolTip("Comma-separated neurons per hidden layer, e.g. 32  or  64, 32  or  128, 64, 32.\n"
                              "0 or empty = no hidden layer (linear / logistic-regression classifier).")
                ed.setPlaceholderText("e.g. 64, 32")
                self.ed_hidden[k] = ed
                row.addWidget(label("hidden layers", "muted"))
                row.addWidget(ed, 1)
            else:
                self.sp_lstm_h = QSpinBox()
                self.sp_lstm_h.setRange(1, 512)
                self.sp_lstm_h.setValue(core.LAB_SPEC.lstm_hidden)
                self.sp_lstm_h.setSuffix("  units")
                self.sp_lstm_l = QSpinBox()
                self.sp_lstm_l.setRange(1, 4)
                self.sp_lstm_l.setValue(core.LAB_SPEC.lstm_layers)
                self.sp_lstm_l.setSuffix("  layer(s)")
                row.addWidget(label("hidden", "muted"))
                row.addWidget(self.sp_lstm_h, 1)
                row.addWidget(self.sp_lstm_l, 1)
            arch.add(row)
            info = label("", wrap=True)
            info.setStyleSheet("font-size: 11px;")
            info.setTextFormat(Qt.RichText)
            self.arch_info[k] = info
            arch.add(info)
        pr = QHBoxLayout()
        pr.setSpacing(6)
        for name in PRESETS:
            b = button(name, "ghost")
            b.clicked.connect(lambda _=False, n=name: self._apply_preset(n))
            pr.addWidget(b)
        arch.add(label("Presets", "statLabel"))
        arch.add(pr)
        lv.addWidget(arch)

        # -- training protocol ----------------------------------------------
        proto = Card("Training protocol", "Lab manual §7 defaults")
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(9)
        self.sp_lr = QDoubleSpinBox()
        self.sp_lr.setDecimals(5)
        self.sp_lr.setRange(1e-5, 1.0)
        self.sp_lr.setSingleStep(1e-4)
        self.sp_bs = QSpinBox()
        self.sp_bs.setRange(8, 1024)
        self.sp_ep = QSpinBox()
        self.sp_ep.setRange(1, 500)
        self.sp_pat = QSpinBox()
        self.sp_pat.setRange(1, 100)
        self.sp_seed = QSpinBox()
        self.sp_seed.setRange(0, 2 ** 31 - 1)
        self.sp_rep = QSpinBox()
        self.sp_rep.setRange(1, 20)
        self.sp_rep.setToolTip("Train every model this many times with seeds seed, seed+1, …\n"
                               "1 → error bars are 95% bootstrap confidence intervals over test windows.\n"
                               "≥2 → error bars can show mean ± 1 sd across seeds (training variability).")
        self.chk_gpu = QCheckBox("Use GPU if available")
        for lab, wdg in (("Learning rate (Adam)", self.sp_lr), ("Batch size", self.sp_bs), ("Max epochs", self.sp_ep),
                         ("Early-stop patience", self.sp_pat), ("Random seed", self.sp_seed),
                         ("Repeats (seeds) for error bars", self.sp_rep)):
            form.addRow(label(lab, "muted"), wdg)
        proto.add(form)
        proto.add(self.chk_gpu)
        self.lbl_proto = label("", wrap=True)
        self.lbl_proto.setTextFormat(Qt.RichText)
        self.lbl_proto.setStyleSheet("font-size: 11px;")
        proto.add(self.lbl_proto)
        rs = button("↺  Reset protocol to lab spec", "ghost")
        rs.clicked.connect(self._reset_protocol)
        proto.add(rs)
        for sp in (self.sp_lr, self.sp_bs, self.sp_ep, self.sp_pat):
            sp.valueChanged.connect(lambda _: self._check_protocol())
        self._reset_protocol()
        lv.addWidget(proto)

        # -- run --------------------------------------------------------------
        run = Card("Run")
        self.btn_train = button("⚡  Train & evaluate", "primary")
        self.btn_train.setEnabled(False)
        self.btn_train.clicked.connect(self.start_training)
        self.btn_stop = button("■  Stop", "danger")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_job)
        br = QHBoxLayout()
        br.addWidget(self.btn_train, 3)
        br.addWidget(self.btn_stop, 1)
        run.add(br)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFormat("idle")
        self.progress.setValue(0)
        run.add(self.progress)
        tr = QHBoxLayout()
        self.lbl_clock = label("⏱ 0.0 s")
        self.lbl_clock.setStyleSheet(f"font-size: 24px; font-weight: 800; color: {T['accent']};")
        tr.addWidget(self.lbl_clock)
        self.lbl_clock_sub = label("total training time", "muted", wrap=True)
        tr.addWidget(self.lbl_clock_sub, 1)
        run.add(tr)
        self.lbl_times = label("", "mono", wrap=True)
        self.lbl_times.setTextFormat(Qt.RichText)
        run.add(self.lbl_times)
        if not TORCH_OK:
            warn = label("PyTorch is not installed → pip install torch", wrap=True)
            warn.setStyleSheet(f"color: {T['bad']}; font-weight: 700;")
            run.add(warn)
        lv.addWidget(run)
        lv.addStretch(1)
        sl = scroll_page(left)
        sl.setFixedWidth(410)
        h.addWidget(sl)

        # -- right side: tabs + log ------------------------------------------
        right = QSplitter(Qt.Vertical)
        right.setChildrenCollapsible(False)
        tabs = QTabWidget()
        self.pc_live = PlotCard("Live training history", "Train / validation cross-entropy per epoch · "
                                "◯ marks the best validation epoch (restored before testing)", 400, (10, 4.4))
        self.cb_focus = QComboBox()
        for k in core.MODEL_KEYS:
            self.cb_focus.addItem(core.MODEL_LABELS[k], k)
        self.cb_focus.setCurrentIndex(2)
        self.cb_focus.currentIndexChanged.connect(lambda _: self._draw_live())
        self.pc_live.add_control(self.cb_focus)
        tabs.addTab(self._wrap(self.pc_live), "Live loss")
        self.pc_arch = PlotCard("Network diagram", "Updates as you edit the architecture · neurons beyond 8 per "
                                "layer are summarised with ⋮", 640, (12, 10))
        tabs.addTab(self._wrap(scroll_page(self._wrap(self.pc_arch))), "Network diagram")
        self.pc_time_train = PlotCard("Training time", "Wall-clock seconds per model and cumulative time per epoch",
                                      400, (11, 4.6))
        tabs.addTab(self._wrap(self.pc_time_train), "Training time")
        self.train_tabs = tabs
        right.addWidget(tabs)
        logc = Card("Training log")
        self.log = QPlainTextEdit()
        self.log.setObjectName("mono")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(8000)
        logc.add(self.log, 1)
        right.addWidget(logc)
        right.setSizes([640, 240])
        h.addWidget(right, 1)

        # connect architecture editors (after every widget exists)
        self._arch_timer = QTimer(self)
        self._arch_timer.setSingleShot(True)
        self._arch_timer.setInterval(180)
        self._arch_timer.timeout.connect(self._draw_arch)
        for ed in self.ed_hidden.values():
            ed.textChanged.connect(lambda _: self._on_arch_changed())
        self.sp_lstm_h.valueChanged.connect(lambda _: self._on_arch_changed())
        self.sp_lstm_l.valueChanged.connect(lambda _: self._on_arch_changed())
        for cb in self.chk_models.values():
            cb.toggled.connect(lambda _: self._on_arch_changed())
        return w

    def _reset_protocol(self):
        c = core.LAB_SPEC
        self.sp_lr.setValue(c.lr)
        self.sp_bs.setValue(c.batch_size)
        self.sp_ep.setValue(c.max_epochs)
        self.sp_pat.setValue(c.patience)
        self.sp_seed.setValue(c.seed)
        self.sp_rep.setValue(c.repeats)
        self.chk_gpu.setChecked(False)
        self._check_protocol()

    def _protocol_deviations(self):
        c = core.LAB_SPEC
        dev = []
        for name, val, spec in (("learning rate", self.sp_lr.value(), c.lr), ("batch size", self.sp_bs.value(), c.batch_size),
                                ("max epochs", self.sp_ep.value(), c.max_epochs),
                                ("patience", self.sp_pat.value(), c.patience)):
            if abs(val - spec) > 1e-12:
                dev.append(f"{name} {val:g} (spec {spec:g})")
        return dev

    def _check_protocol(self):
        dev = self._protocol_deviations()
        risky = self.sp_ep.value() < 10 or self.sp_lr.value() < 1e-4 or self.sp_lr.value() > 0.05 or self.sp_pat.value() < 3
        if not dev:
            self.lbl_proto.setText(f"<span style='color:{T['good']}'>✓ protocol matches the lab manual</span>")
        else:
            col = T["bad"] if risky else "#fbbf24"
            self.lbl_proto.setText(f"<span style='color:{col}'>{'⚠ likely to under-train: ' if risky else '⚠ differs from '
                                   'lab spec: '}{', '.join(dev)}</span>")

    def _apply_preset(self, name):
        m, f, lh, ll = PRESETS[name]
        self.ed_hidden["mlp"].setText(core.hidden_text(m))
        self.ed_hidden["flat"].setText(core.hidden_text(f))
        self.sp_lstm_h.setValue(lh)
        self.sp_lstm_l.setValue(ll)

    def _arch_cfg(self, strict=True):
        """Build a TrainConfig from the editors. Raises ValueError on invalid input when strict."""
        hidden = {}
        for k, ed in self.ed_hidden.items():
            try:
                hidden[k] = core.parse_hidden(ed.text())
            except ValueError:
                if strict:
                    raise ValueError(f"{core.MODEL_LABELS[k]}: invalid hidden-layer list '{ed.text()}'")
                hidden[k] = core.LAB_SPEC.mlp_hidden if k == "mlp" else core.LAB_SPEC.flat_hidden
        return core.TrainConfig(lr=self.sp_lr.value(), batch_size=self.sp_bs.value(), max_epochs=self.sp_ep.value(),
                                patience=self.sp_pat.value(), seed=self.sp_seed.value(),
                                use_gpu=self.chk_gpu.isChecked(), mlp_hidden=hidden["mlp"],
                                flat_hidden=hidden["flat"], lstm_hidden=self.sp_lstm_h.value(),
                                lstm_layers=self.sp_lstm_l.value(), repeats=self.sp_rep.value())

    def _on_arch_changed(self):
        cfg = self._arch_cfg(strict=False)
        for k in core.MODEL_KEYS:
            ok_input = True
            if k in self.ed_hidden:
                try:
                    core.parse_hidden(self.ed_hidden[k].text())
                except ValueError:
                    ok_input = False
                self.ed_hidden[k].setStyleSheet("" if ok_input else f"border: 1px solid {T['bad']};")
            if not ok_input:
                self.arch_info[k].setText(f"<span style='color:{T['bad']}'>invalid — use numbers like 64, 32</span>")
                continue
            spec = core.is_lab_spec(k, cfg)
            badge = (f"<span style='color:{T['good']}'>✓ lab spec</span>" if spec else
                     f"<span style='color:#fbbf24'>⚠ differs from lab spec</span>")
            if k == "flat":
                badge = f"<span style='color:{T['muted']}'>optional extension</span>"
            self.arch_info[k].setText(f"<span style='color:{T['text']}'>{core.arch_string(k, cfg)}</span>"
                                      f" &nbsp;·&nbsp; <b>{core.count_params(k, cfg):,}</b> params &nbsp;·&nbsp; {badge}")
        self._arch_timer.start()

    def _draw_arch(self):
        cfg = self._arch_cfg(strict=False)
        kinds = [k for k in core.MODEL_KEYS if self.chk_models[k].isChecked()] or core.MODEL_KEYS
        self.pc_arch.canvas.setMinimumHeight(int(215 * len(kinds) + 40))
        self.pc_arch.draw(lambda f: core.plot_architecture(f, cfg, kinds))

    def _log(self, msg):
        self.log.appendPlainText(msg)

    # -- job plumbing ---------------------------------------------------------
    def _start_job(self, kind, job, on_progress):
        self._job = kind
        self._thread = QThread(self)
        self._worker = JobWorker(job)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.progress.connect(on_progress)
        self._worker.log.connect(self._log)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.finished.connect(self._thread.deleteLater)
        self._set_busy(kind)
        self._clock.start()
        self._model_t0 = 0
        self._tick.start()
        self._thread.start()

    def _set_busy(self, kind):
        idle = kind is None
        ready = idle and self.data is not None and TORCH_OK
        self.btn_train.setEnabled(ready)
        self.btn_search.setEnabled(ready)
        self.btn_load.setEnabled(idle)
        self.btn_stop.setEnabled(kind == "train")
        self.btn_search_stop.setEnabled(kind == "search")

    def stop_job(self):
        if self._worker:
            self._worker.stop()
            self.btn_stop.setEnabled(False)
            self.btn_search_stop.setEnabled(False)
            self.progress.setFormat("stopping…")
            self.search_progress.setFormat("stopping…")

    def _update_clock(self):
        if not self._clock.isValid():
            return
        t = self._clock.elapsed() / 1000
        if self._job == "train":
            self.lbl_clock.setText(f"⏱ {t:.1f} s")
            cur = (self._clock.elapsed() - self._model_t0) / 1000
            self.lbl_clock_sub.setText(f"total · {self._model_name} running {cur:.1f} s")
        elif self._job == "search":
            self.lbl_search_clock.setText(f"⏱ {t:.1f} s")

    @Slot(str)
    def _on_failed(self, tb):
        self._log("✗ ERROR\n" + tb)
        QMessageBox.critical(self, "Job failed", tb.strip().splitlines()[-1])

    @Slot()
    def _on_thread_finished(self):
        self._tick.stop()
        self._update_clock()
        job = self._job
        self._thread = self._worker = None
        self._job = None
        self._set_busy(None)
        if job == "train":
            self.progress.setFormat("done" if self.evals else "idle")
            self.lbl_clock_sub.setText("total wall-clock time of the last run")
        else:
            self.search_progress.setFormat("done" if self.search_rows else "idle")
        self._update_model_pill()
        self._refresh_report()

    # -- training job -----------------------------------------------------------
    def start_training(self):
        if self.data is None or self._thread is not None:
            return
        kinds = [k for k in core.MODEL_KEYS if self.chk_models[k].isChecked()]
        if not kinds:
            QMessageBox.information(self, "QUADLAB", "Select at least one model.")
            return
        try:
            cfg = self._arch_cfg(strict=True)
        except ValueError as exc:
            QMessageBox.warning(self, "Architecture", str(exc))
            return
        dev = self._protocol_deviations()
        if dev and (cfg.max_epochs < 10 or cfg.lr < 1e-4 or cfg.patience < 3):
            ans = QMessageBox.question(
                self, "Training settings look too weak",
                "These settings usually give near-chance accuracy:\n\n  • " + "\n  • ".join(dev) +
                "\n\nReset the protocol to the lab spec (lr 0.001, batch 64, 30 epochs, patience 4) before training?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if ans == QMessageBox.Yes:
                self._reset_protocol()
                cfg = self._arch_cfg(strict=True)
        self._cfg_run, self._kinds = cfg, kinds
        self._run_id += 1
        self._chance_warned = False
        for k in kinds:
            self.results.pop(k, None)
            self.evals.pop(k, None)
            self.live.pop(k, None)
        d = self.data
        self._log("━" * 84)
        self._log(f"RUN #{self._run_id}   seed {cfg.seed} · lr {cfg.lr} · batch {cfg.batch_size} · "
                  f"≤{cfg.max_epochs} epochs · patience {cfg.patience}")
        self._log("Shapes  " + "  ".join(f"X_{s}{d.X[s].shape}" for s in core.SPLITS))
        for k in kinds:
            self._log(f"  {core.MODEL_SHORT[k]:<10} {core.arch_string(k, cfg):<26} {core.count_params(k, cfg):>8,} params")
        self.progress.setValue(0)
        self.progress.setFormat("starting…")
        self.lbl_times.setText("")
        self.pill_models.set("training…", "busy")
        self.train_tabs.setCurrentIndex(0)

        def job(w):
            R = cfg.repeats
            for i, k in enumerate(kinds):
                w.progress.emit(dict(type="model_started", k=k, i=i))
                w.log.emit(f"▶ {core.MODEL_LABELS[k]}   [{core.arch_string(k, cfg)}]   input {core.MODEL_INPUT[k]}"
                           + (f"   ×{R} seeds" if R > 1 else ""))
                runs, secs, main = [], [], None
                for rep in range(R):
                    cr = core.replace(cfg, seed=cfg.seed + rep)
                    w.progress.emit(dict(type="repeat", k=k, rep=rep))
                    res = core.train_model(k, d, cr,
                                           on_epoch=lambda kind, ep, m: w.progress.emit(
                                               dict(type="epoch", k=kind, ep=ep, m=m)),
                                           should_stop=lambda: w.stop_flag)
                    probs, res.infer_ms = core.timed_predict(res.model, d.X["test"])
                    ev = core.evaluate(d.y["test"], probs)
                    runs.append(ev)
                    secs.append(res.seconds)
                    if rep == 0:
                        main = (res, ev)
                        why = "early stop (patience reached)" if res.stopped_early else "max epochs reached"
                        w.log.emit(f"  ✓ {res.epochs_run} epochs · {why} · best val-loss epoch {res.best_epoch} "
                                   f"restored · {res.n_params:,} params · device {res.device}")
                        w.log.emit(f"  ⏱ training {res.seconds:.2f} s  ({res.sec_per_epoch * 1000:.0f} ms/epoch) · "
                                   f"test inference {res.infer_ms:.1f} ms for {len(d.y['test'])} windows")
                    if R > 1:
                        w.log.emit(f"  · seed {cr.seed}: acc {ev['accuracy']:.4f} · macro-F1 {ev['macro_f1']:.4f}"
                                   f" · {res.seconds:.2f} s")
                res, ev = main
                if R > 1:
                    core.attach_seed_runs(ev, runs, secs)
                    res.seed_seconds = secs
                w.log.emit(f"  ★ TEST  acc {core.format_with_error(ev, 'accuracy')} · "
                           f"macro-F1 {core.format_with_error(ev, 'macro_f1')} · "
                           f"macro-P {ev['macro_precision']:.4f} · macro-R {ev['macro_recall']:.4f}")
                w.progress.emit(dict(type="model_done", k=k, res=res, ev=ev))

        self._start_job("train", job, self._on_train_progress)

    @Slot(object)
    def _on_train_progress(self, p):
        t = p["type"]
        if t == "model_started":
            k = p["k"]
            self._model_idx = p["i"]
            self._model_name = core.MODEL_SHORT[k]
            self._model_t0 = self._clock.elapsed()
            self.cb_focus.setCurrentIndex(core.MODEL_KEYS.index(k))
            self.live[k] = {"history": {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []},
                            "best_epoch": 0}
            self._rep = 0
        elif t == "repeat":
            self._rep = p["rep"]
            self.live[p["k"]] = {"history": {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []},
                                 "best_epoch": 0}
            if self._rep:
                self._log(f"  ↻ repeat {self._rep + 1}/{self._cfg_run.repeats}  (seed {self._cfg_run.seed + self._rep})")
        elif t == "epoch":
            k, ep, m = p["k"], p["ep"], p["m"]
            lv = self.live.setdefault(k, {"history": {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []},
                                          "best_epoch": 0})
            for key in ("train_loss", "val_loss", "train_acc", "val_acc"):
                lv["history"][key].append(m[key])
            lv["best_epoch"] = m["best_epoch"]
            flag = "★" if m["best_epoch"] == ep else " "
            if self._rep:
                if self.cb_focus.currentData() == k:
                    self._draw_live(live=True)
                n, E, R = len(self._kinds), self._cfg_run.max_epochs, self._cfg_run.repeats
                self.progress.setValue(int(1000 * (self._model_idx * R + self._rep + ep / E) / (n * R)))
                self.progress.setFormat(f"{core.MODEL_SHORT[k]} · seed {self._rep + 1}/{R} · epoch {ep}/{E}")
                return
            self._log(f"  {flag} epoch {ep:>2}   train {m['train_loss']:.4f}   val {m['val_loss']:.4f}   "
                      f"val-acc {m['val_acc'] * 100:5.1f}%   patience {m['wait']}/{self._cfg_run.patience}   "
                      f"{m['epoch_time'] * 1000:6.0f} ms")
            n, E, R = len(self._kinds), self._cfg_run.max_epochs, self._cfg_run.repeats
            self.progress.setValue(int(1000 * (self._model_idx * R + self._rep + ep / E) / (n * R)))
            self.progress.setFormat(f"{core.MODEL_SHORT[k]} · " + (f"seed {self._rep + 1}/{R} · " if R > 1 else "")
                                    + f"epoch {ep}/{E}")
            if self.cb_focus.currentData() == k:
                self._draw_live(live=True)
        elif t == "model_done":
            k, res, ev = p["k"], p["res"], p["ev"]
            self.results[k] = res
            self.evals[k] = ev
            self.live[k] = {"history": res.history, "best_epoch": res.best_epoch}
            self.progress.setValue(int(1000 * (self._model_idx + 1) / len(self._kinds)))
            self.run_log.append(dict(run=self._run_id, model=core.MODEL_LABELS[k], architecture=res.arch,
                                     params=res.n_params,
                                     seed=(f"{res.cfg.seed}–{res.cfg.seed + res.cfg.repeats - 1}"
                                           if res.cfg.repeats > 1 else res.cfg.seed),
                                     acc_err=core.format_with_error(ev, "accuracy"), epochs=res.epochs_run,
                                     best_epoch=res.best_epoch, train_s=res.seconds, accuracy=ev["accuracy"],
                                     macro_f1=ev["macro_f1"], color=core.MODEL_COLORS[k]))
            self.lbl_times.setText("<br>".join(
                f"<span style='color:{core.MODEL_COLORS[kk]}'>■ {core.MODEL_SHORT[kk]}</span>&nbsp; "
                f"{self.results[kk].seconds:.2f} s"
                + (f" (mean {np.mean(self.results[kk].seed_seconds):.2f} ± {np.std(self.results[kk].seed_seconds, ddof=1):.2f}"
                   f" over {len(self.results[kk].seed_seconds)} seeds)" if len(self.results[kk].seed_seconds) > 1 else "")
                + f" · {self.results[kk].epochs_run} ep · "
                f"{self.results[kk].sec_per_epoch * 1000:.0f} ms/epoch"
                for kk in core.MODEL_KEYS if kk in self.results))
            if k in ("flat", "lstm") and ev["accuracy"] < 0.5 and not getattr(self, "_chance_warned", False):
                self._chance_warned = True
                c = res.cfg
                msg = (f"{core.MODEL_LABELS[k]} reached only {ev['accuracy']:.1%} test accuracy (chance = 20%, expected "
                       f"≈ 94–98%).\nIt trained {res.epochs_run} epoch(s) with lr {c.lr:g}, batch {c.batch_size}, "
                       f"patience {c.patience}, architecture {res.arch}.\n\nCommon causes: max epochs or patience too "
                       "low, learning rate too small/large, or a very small hidden layer. Use "
                       "'Reset protocol to lab spec' and the 'Lab spec' preset, then train again.")
                self._log("⚠ " + msg.replace("\n", " "))
                QMessageBox.warning(self, "Model barely trained", msg)
            self._draw_live()
            self.pc_time_train.draw(lambda f: core.plot_training_time(f, self.results))
            self._refresh_results()
            self._refresh_tracking()
            self._update_model_pill()

    def _draw_live(self, live=False):
        k = self.cb_focus.currentData()
        self.pc_live.draw(lambda f: core.plot_history(f, self.live, k, live=live))

    def _update_model_pill(self):
        n = len(self.evals)
        self.pill_models.set(f"{n} / 3 models evaluated", "ok" if n else "idle")

    # ═════════════════════════════════════════════════════════════════════════
    # PAGE 4 — Minimum network: sweep hidden sizes, find the smallest that works
    # ═════════════════════════════════════════════════════════════════════════
    def _page_search(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 6, 0)
        v.setSpacing(16)
        ctl = Card("Minimum-network search",
                   "Trains each model with ONE hidden layer of every size listed (full protocol, early stopping). "
                   "The minimum network is the one with the fewest trainable parameters whose best validation "
                   "accuracy reaches the target. Test accuracy is reported but never used for the choice.")
        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(10)
        self.chk_search = {}
        mr = QHBoxLayout()
        for k in core.MODEL_KEYS:
            cb = QCheckBox(core.MODEL_SHORT[k])
            cb.setChecked(True)
            cb.setStyleSheet(f"font-weight: 800; color: {core.MODEL_COLORS[k]};")
            self.chk_search[k] = cb
            mr.addWidget(cb)
        mr.addStretch(1)
        g.addWidget(label("Models", "muted"), 0, 0)
        g.addLayout(mr, 0, 1)
        self.ed_sizes = QLineEdit("0, 1, 2, 4, 8, 16, 32, 64")
        self.ed_sizes.setValidator(QRegularExpressionValidator(HIDDEN_RE, self.ed_sizes))
        self.ed_sizes.setToolTip("Hidden-layer sizes to try. 0 = no hidden layer (MLPs only; skipped for LSTM).")
        g.addWidget(label("Hidden sizes to try", "muted"), 1, 0)
        g.addWidget(self.ed_sizes, 1, 1)
        self.sp_target = QDoubleSpinBox()
        self.sp_target.setRange(20.0, 100.0)
        self.sp_target.setDecimals(1)
        self.sp_target.setSingleStep(1.0)
        self.sp_target.setValue(90.0)
        self.sp_target.setSuffix(" %  validation accuracy")
        self.sp_target.valueChanged.connect(lambda _: self._refresh_search())
        g.addWidget(label("Target", "muted"), 2, 0)
        g.addWidget(self.sp_target, 2, 1)
        ctl.add(g)
        br = QHBoxLayout()
        self.btn_search = button("◇  Find minimum network", "primary")
        self.btn_search.setEnabled(False)
        self.btn_search.clicked.connect(self.start_search)
        self.btn_search_stop = button("■  Stop", "danger")
        self.btn_search_stop.setEnabled(False)
        self.btn_search_stop.clicked.connect(self.stop_job)
        self.btn_use_min = button("↳  Use minimum sizes in Train")
        self.btn_use_min.setEnabled(False)
        self.btn_use_min.clicked.connect(self._use_minimum)
        self.search_progress = QProgressBar()
        self.search_progress.setRange(0, 1000)
        self.search_progress.setFormat("idle")
        self.search_progress.setValue(0)
        self.lbl_search_clock = label("⏱ 0.0 s")
        self.lbl_search_clock.setStyleSheet(f"font-size: 18px; font-weight: 800; color: {T['accent']};")
        br.addWidget(self.btn_search)
        br.addWidget(self.btn_search_stop)
        br.addWidget(self.search_progress, 1)
        br.addWidget(self.lbl_search_clock)
        br.addWidget(self.btn_use_min)
        ctl.add(br)
        v.addWidget(ctl)

        stats = QHBoxLayout()
        stats.setSpacing(14)
        self.st_min = {}
        for k in core.MODEL_KEYS:
            sc = StatCard(f"Minimum {core.MODEL_SHORT[k]}", "—", "run the search", core.MODEL_COLORS[k])
            self.st_min[k] = sc
            stats.addWidget(sc)
        v.addLayout(stats)
        self.pc_min = PlotCard("Network size vs accuracy", "Each point = one trained network · numbers = neurons in "
                               "the hidden layer · ★ = minimum network", 430, (13, 5.2))
        v.addWidget(self.pc_min)
        self.pc_min_arch = PlotCard("Minimum networks", "Neuron-level diagram of the smallest network per model that "
                                    "meets the target", 560, (13, 9))
        v.addWidget(self.pc_min_arch)
        tc = Card("All tried networks")
        self.tbl_search = make_table(0, 10, ["Model", "Hidden", "Architecture", "Params", "Val acc", "Test acc",
                                             "Test F1", "Epochs", "Time (s)", "≥ target"])
        self.tbl_search.setMinimumHeight(260)
        tc.add(self.tbl_search)
        v.addWidget(tc)
        return scroll_page(w)

    def start_search(self):
        if self.data is None or self._thread is not None:
            return
        kinds = [k for k in core.MODEL_KEYS if self.chk_search[k].isChecked()]
        try:
            sizes = sorted({int(t) for t in self.ed_sizes.text().replace(" ", "").split(",") if t != ""})
            base = self._arch_cfg(strict=False)
        except ValueError:
            QMessageBox.warning(self, "QUADLAB", "Sizes must be a comma-separated list of integers.")
            return
        if not kinds or not sizes:
            QMessageBox.information(self, "QUADLAB", "Choose at least one model and one size.")
            return
        self.search_rows = []
        self._search_total = sum(1 for k in kinds for s in sizes if not (k == "lstm" and s <= 0))
        self.search_progress.setValue(0)
        self.search_progress.setFormat(f"0 / {self._search_total} networks")
        self._log("━" * 84)
        self._log(f"MINIMUM-NETWORK SEARCH  sizes {sizes}  models {', '.join(core.MODEL_SHORT[k] for k in kinds)}")
        self._refresh_search()
        d = self.data

        def job(w):
            core.min_network_search(kinds, d, base, sizes, on_row=lambda r: w.progress.emit(dict(type="row", row=r)),
                                    should_stop=lambda: w.stop_flag)

        self._start_job("search", job, self._on_search_progress)

    @Slot(object)
    def _on_search_progress(self, p):
        r = p["row"]
        self.search_rows.append(r)
        n = len(self.search_rows)
        self.search_progress.setValue(int(1000 * n / max(1, self._search_total)))
        self.search_progress.setFormat(f"{n} / {self._search_total} networks")
        self._log(f"  {core.MODEL_SHORT[r['kind']]:<10} size {r['size']:>4}  {r['arch']:<22} {r['params']:>8,} params"
                  f"  val {r['val_acc']:.3f}  test {r['test_acc']:.3f}  {r['seconds']:.2f}s")
        self._refresh_search()

    def _refresh_search(self):
        rows, tgt = self.search_rows, self.sp_target.value() / 100
        self.pc_min.draw(lambda f: core.plot_min_network(f, rows, tgt))
        mins = core.find_minimum(rows, tgt)
        found = [k for k in core.MODEL_KEYS if mins.get(k)]
        for k in core.MODEL_KEYS:
            m = mins.get(k)
            tried = [r for r in rows if r["kind"] == k]
            if m:
                self.st_min[k].set(f"{m['params']:,} params", f"{m['arch']} · val {m['val_acc']:.1%} · "
                                                             f"test {m['test_acc']:.1%} · {m['seconds']:.1f}s")
            elif tried:
                best = max(tried, key=lambda r: r["val_acc"])
                self.st_min[k].set("not reached", f"best tried {best['arch']} · val {best['val_acc']:.1%}")
            else:
                self.st_min[k].set("—", "run the search")
        if found:
            cfg = core.cfg_from_minimum(core.LAB_SPEC, mins)
            notes = {k: f"val {mins[k]['val_acc']:.1%} · test {mins[k]['test_acc']:.1%}" for k in found}
            self.pc_min_arch.canvas.setMinimumHeight(int(215 * len(found) + 60))
            self.pc_min_arch.draw(lambda f: core.plot_architecture(
                f, cfg, found, f"Smallest networks with ≥ {tgt:.0%} validation accuracy", notes))
        else:
            self.pc_min_arch.draw(lambda f: core._empty(f, "No network has reached the target yet"))
        self.btn_use_min.setEnabled(bool(found))
        self.tbl_search.setRowCount(len(rows))
        for i, r in enumerate(rows):
            k = r["kind"]
            is_min = mins.get(k) is r
            set_cell(self.tbl_search, i, 0, core.MODEL_SHORT[k], core.MODEL_COLORS[k], True, Qt.AlignLeft)
            set_cell(self.tbl_search, i, 1, r["size"])
            set_cell(self.tbl_search, i, 2, r["arch"], T["good"] if is_min else None, is_min)
            set_cell(self.tbl_search, i, 3, f"{r['params']:,}")
            set_cell(self.tbl_search, i, 4, f"{r['val_acc']:.3f}")
            set_cell(self.tbl_search, i, 5, f"{r['test_acc']:.3f}")
            set_cell(self.tbl_search, i, 6, f"{r['test_f1']:.3f}")
            set_cell(self.tbl_search, i, 7, f"{r['best_epoch']}/{r['epochs_run']}")
            set_cell(self.tbl_search, i, 8, f"{r['seconds']:.2f}")
            set_cell(self.tbl_search, i, 9, ("★ minimum" if is_min else "✓") if r["val_acc"] >= tgt else "✗",
                     T["good"] if r["val_acc"] >= tgt else T["bad"], is_min)
        self._refresh_report()

    def _use_minimum(self):
        mins = core.find_minimum(self.search_rows, self.sp_target.value() / 100)
        if mins.get("mlp"):
            self.ed_hidden["mlp"].setText(str(mins["mlp"]["size"]))
        if mins.get("flat"):
            self.ed_hidden["flat"].setText(str(mins["flat"]["size"]))
        if mins.get("lstm"):
            self.sp_lstm_h.setValue(mins["lstm"]["size"])
            self.sp_lstm_l.setValue(1)
        self.nav_group.button(2).setChecked(True)
        self._go(2)
        self.train_tabs.setCurrentIndex(1)

    # ═════════════════════════════════════════════════════════════════════════
    # PAGE 5 — Results: metrics, confusion comparison, per-class, timing, log
    # ═════════════════════════════════════════════════════════════════════════
    def _page_results(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 6, 0)
        v.setSpacing(16)
        mc = Card("Test-set metrics", "Held-out test flights only · evaluated after best-validation checkpoint restore"
                  " · accuracy / macro-F1 shown with 95% bootstrap CI [low–high], or mean ± sd when Repeats ≥ 2")
        self.tbl_metrics = make_table(0, 12, ["Model", "Architecture", "Params", "Accuracy", "Macro-P", "Macro-R",
                                              "Macro-F1", "Best ep", "Epochs", "Train time", "ms / epoch",
                                              "Test infer."])
        self.tbl_metrics.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl_metrics.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        mc.add(self.tbl_metrics)
        v.addWidget(mc)

        self.pc_cmc = PlotCard("Which model estimates each maneuver best?",
                               "Row-normalised confusion matrices side by side · green frame = best recall for that "
                               "maneuver · right panel = recall table, ★ = winner", 470, (15, 5.6))
        v.addWidget(self.pc_cmc)
        self.lbl_winners = label("", wrap=True)
        self.lbl_winners.setTextFormat(Qt.RichText)
        wc = Card("Verdict per maneuver")
        wc.add(self.lbl_winners)
        v.addWidget(wc)

        row = QHBoxLayout()
        row.setSpacing(16)
        self.pc_cmp = PlotCard("Model comparison", "Test accuracy and macro-F1 with error bars", 380, (7, 4.4))
        self.pc_pcf = PlotCard("Per-class F1", "Which maneuvers benefit from history? (with error bars)", 380, (7, 4.4))
        self.cb_err = QComboBox()
        for key, name in core.ERR_MODES.items():
            self.cb_err.addItem(f"error bars: {name}", key)
        self.cb_err.setToolTip("auto = mean ± sd over seeds when Repeats ≥ 2, otherwise 95% bootstrap CI.\n"
                               "Bootstrap CI resamples the 270 test windows 2000 times (sampling uncertainty).\n"
                               "Seed sd measures how much results change when training is repeated.")
        self.cb_err.currentIndexChanged.connect(lambda _: self._on_err_mode())
        self.pc_cmp.add_control(self.cb_err)
        row.addWidget(self.pc_cmp)
        row.addWidget(self.pc_pcf)
        v.addLayout(row)

        row2 = QHBoxLayout()
        row2.setSpacing(16)
        self.pc_cm = PlotCard("Confusion matrix (single model)", "Rows = true, columns = predicted", 440, (6.4, 5.4))
        self.cb_cm_model = QComboBox()
        for k in core.MODEL_KEYS:
            self.cb_cm_model.addItem(core.MODEL_LABELS[k], k)
        self.cb_cm_model.setCurrentIndex(2)
        self.chk_norm = QCheckBox("row-normalised")
        self.pc_cm.add_control(self.cb_cm_model)
        self.pc_cm.add_control(self.chk_norm)
        self.cb_cm_model.currentIndexChanged.connect(lambda _: self._refresh_cm())
        self.chk_norm.toggled.connect(lambda _: self._refresh_cm())
        row2.addWidget(self.pc_cm, 6)
        pcc = Card("Per-class report", "Precision · recall · F1 · support for the selected model")
        self.tbl_pc = make_table(0, 5, ["Class", "Precision", "Recall", "F1  (95% CI)", "Support"])
        pcc.add(self.tbl_pc)
        self.lbl_conf = label("", "muted", wrap=True)
        self.lbl_conf.setTextFormat(Qt.RichText)
        pcc.add(self.lbl_conf)
        pcc.lay.addStretch(1)
        row2.addWidget(pcc, 5)
        v.addLayout(row2)

        self.pc_time = PlotCard("Training time", "Total wall-clock training time (train + validation passes) and "
                                "cumulative time per epoch", 380, (11, 4.6))
        v.addWidget(self.pc_time)

        lc = Card("Experiment log", "Every training run in this session — change the neurons per layer, train again, "
                  "and compare here")
        self.tbl_runs = make_table(0, 9, ["Run", "Model", "Architecture", "Params", "Seed(s)", "Epochs", "Train time",
                                          "Accuracy (± error)", "Macro-F1"])
        self.tbl_runs.setMinimumHeight(200)
        lc.add(self.tbl_runs)
        clr = button("Clear log", "ghost")
        clr.clicked.connect(self._clear_runs)
        lc.header.addWidget(clr, 0, Qt.AlignTop)
        v.addWidget(lc)
        return scroll_page(w)

    def _refresh_results(self):
        ev, res = self.evals, self.results
        keys = [k for k in core.MODEL_KEYS if k in ev]
        self.tbl_metrics.setRowCount(len(keys))
        best_f1 = max((ev[k]["macro_f1"] for k in keys), default=None)
        fastest = min((res[k].seconds for k in keys if k in res), default=None)
        for r, k in enumerate(keys):
            e, rr = ev[k], res.get(k)
            set_cell(self.tbl_metrics, r, 0, core.MODEL_LABELS[k], core.MODEL_COLORS[k], True, Qt.AlignLeft)
            set_cell(self.tbl_metrics, r, 1, rr.arch if rr else "–", T["muted"])
            set_cell(self.tbl_metrics, r, 2, f"{rr.n_params:,}" if rr else "–")
            em = core.resolve_err_mode(ev, self.cb_err.currentData() if self.cb_err.currentData() != "none" else "auto")
            for c, m in enumerate(["accuracy", "macro_precision", "macro_recall", "macro_f1"], start=3):
                hl = m == "macro_f1" and e[m] == best_f1
                txt = core.format_with_error(e, m, em) if m in ("accuracy", "macro_f1") else f"{e[m]:.4f}"
                set_cell(self.tbl_metrics, r, c, txt, T["good"] if hl else None, hl)
            if rr:
                set_cell(self.tbl_metrics, r, 7, rr.best_epoch)
                set_cell(self.tbl_metrics, r, 8, rr.epochs_run)
                f = rr.seconds == fastest
                set_cell(self.tbl_metrics, r, 9, f"{rr.seconds:.2f} s", T["good"] if f else None, f)
                set_cell(self.tbl_metrics, r, 10, f"{rr.sec_per_epoch * 1000:.0f}")
                set_cell(self.tbl_metrics, r, 11, f"{rr.infer_ms:.1f} ms")
        fit_table_height(self.tbl_metrics)
        self.pc_cmc.draw(lambda f: core.plot_confusion_compare(f, ev))
        em = self.cb_err.currentData()
        self.pc_cmp.draw(lambda f: core.plot_comparison(f, ev, em))
        self.pc_pcf.draw(lambda f: core.plot_per_class_f1(f, ev, em))
        self.pc_time.draw(lambda f: core.plot_training_time(f, res))
        lines = []
        for cls, ks, rc in core.class_winners(ev):
            ci = core.CLASS_NAMES.index(cls)
            who = ", ".join(f"<b style='color:{core.MODEL_COLORS[k]}'>{core.MODEL_LABELS[k]}</b>" for k in ks)
            lines.append(f"<span style='color:{core.CLASS_COLORS[ci]}; font-weight:800'>{cls}</span>"
                         f" &nbsp;best estimated by&nbsp; {who} &nbsp;<span style='color:{T['muted']}'>"
                         f"(recall {rc:.2f})</span>")
        if keys:
            win = max(keys, key=lambda k: (ev[k]["macro_f1"], ev[k]["accuracy"]))
            lines.append(f"<br><b>Overall winner:</b> <b style='color:{core.MODEL_COLORS[win]}'>"
                         f"{core.MODEL_LABELS[win]}</b> — macro-F1 {ev[win]['macro_f1']:.3f}")
        self.lbl_winners.setText("<br>".join(lines) or "<span style='color:#8b98c2'>Train models to see the verdict."
                                                        "</span>")
        k = self.cb_cm_model.currentData()
        if k not in ev and keys:
            self.cb_cm_model.setCurrentIndex(core.MODEL_KEYS.index(keys[-1]))
        self._refresh_cm()
        self._refresh_runs()

    def _on_err_mode(self):
        if self.cb_err.currentData() == "seed" and self.evals and \
                core.resolve_err_mode(self.evals, "seed") != "seed":
            QMessageBox.information(
                self, "Seed error bars need repeats",
                "'Mean ± 1 sd over seeds' needs each model trained several times.\n\n"
                "Set  Architecture & Train → Training protocol → Repeats (seeds)  to 3–5 and train again.\n"
                "Until then the plots show the 95% bootstrap CI (as stated in the chart title).")
        self._refresh_results()

    def _refresh_cm(self):
        k = self.cb_cm_model.currentData()
        e = self.evals.get(k)
        self.pc_cm.draw(lambda f: core.plot_confusion(f, None if e is None else e["cm"], core.MODEL_LABELS[k],
                                                      self.chk_norm.isChecked()))
        if e is None:
            self.tbl_pc.setRowCount(0)
            self.lbl_conf.setText("")
            return
        pc = e["per_class"]
        self.tbl_pc.setRowCount(len(pc) + 1)
        for r, (cls, row) in enumerate(pc.iterrows()):
            set_cell(self.tbl_pc, r, 0, cls, core.CLASS_COLORS[r], True, Qt.AlignLeft)
            for c, m in enumerate(["precision", "recall", "f1"], start=1):
                set_cell(self.tbl_pc, r, c, f"{row[m]:.3f}")
            lo, hi = e["ci"]["f1"][:, r]
            set_cell(self.tbl_pc, r, 3, f"{row['f1']:.3f}  [{lo:.2f}–{hi:.2f}]")
            set_cell(self.tbl_pc, r, 4, int(row["support"]))
        last = len(pc)
        set_cell(self.tbl_pc, last, 0, "MACRO AVG", T["text"], True, Qt.AlignLeft)
        for c, m in enumerate(["macro_precision", "macro_recall", "macro_f1"], start=1):
            set_cell(self.tbl_pc, last, c, f"{e[m]:.3f}", bold=True)
        set_cell(self.tbl_pc, last, 4, int(pc["support"].sum()), bold=True)
        fit_table_height(self.tbl_pc)
        tc = core.top_confusions(e["cm"], 3)
        txt = "<br>".join(f"<b style='color:{T['bad']}'>{n}×</b>&nbsp; {a} → {b}" for a, b, n in tc) or \
              f"<span style='color:{T['good']}'>No off-diagonal errors.</span>"
        rec = pc["recall"]
        self.lbl_conf.setText(f"<b>Best estimated maneuver:</b> {rec.idxmax()} ({rec.max():.2f}) &nbsp;·&nbsp; "
                              f"<b>worst:</b> {rec.idxmin()} ({rec.min():.2f})<br><br>"
                              f"<b>Most frequent confusions</b><br>{txt}")

    def _refresh_runs(self):
        rows = self.run_log
        self.tbl_runs.setRowCount(len(rows))
        for i, r in enumerate(reversed(rows)):
            set_cell(self.tbl_runs, i, 0, f"#{r['run']}")
            set_cell(self.tbl_runs, i, 1, r["model"], r["color"], True, Qt.AlignLeft)
            set_cell(self.tbl_runs, i, 2, r["architecture"])
            set_cell(self.tbl_runs, i, 3, f"{r['params']:,}")
            set_cell(self.tbl_runs, i, 4, r["seed"])
            set_cell(self.tbl_runs, i, 5, f"{r['best_epoch']}/{r['epochs']}")
            set_cell(self.tbl_runs, i, 6, f"{r['train_s']:.2f} s")
            set_cell(self.tbl_runs, i, 7, r.get("acc_err", f"{r['accuracy']:.4f}"))
            set_cell(self.tbl_runs, i, 8, f"{r['macro_f1']:.4f}")

    def _clear_runs(self):
        self.run_log = []
        self._refresh_runs()

    # ═════════════════════════════════════════════════════════════════════════
    # PAGE 6 — Tracking: predicted vs true maneuver along each test flight
    # ═════════════════════════════════════════════════════════════════════════
    def _page_tracking(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 6, 0)
        v.setSpacing(16)
        self.pc_tl = PlotCard("Flight timeline — true vs predicted maneuver",
                              "One prediction per 2-s window, sorted by window_order · ✕ = misclassified", 520,
                              (12, 6.2))
        self.cb_tflight = QComboBox()
        self.cb_tflight.setMinimumWidth(110)
        self.cb_xaxis = QComboBox()
        self.cb_xaxis.addItem("x: window end time", "end_time_s")
        self.cb_xaxis.addItem("x: window order", "window_order")
        self.pc_tl.add_control(self.cb_tflight)
        self.pc_tl.add_control(self.cb_xaxis)
        self.chk_tl = {}
        for k in core.MODEL_KEYS:
            cb = QCheckBox(core.MODEL_SHORT[k])
            cb.setChecked(True)
            cb.setStyleSheet(f"color: {core.MODEL_COLORS[k]}; font-weight: 700;")
            cb.toggled.connect(lambda _: self._refresh_tracking())
            self.chk_tl[k] = cb
            self.pc_tl.add_control(cb)
        self.cb_tflight.currentIndexChanged.connect(lambda _: self._refresh_tracking())
        self.cb_xaxis.currentIndexChanged.connect(lambda _: self._refresh_tracking())
        v.addWidget(self.pc_tl)

        self.pc_insp = PlotCard("Window inspector", "Scrub through the selected test flight — what did each model "
                                "believe for this two-second window?", 360, (12, 4.2))
        self.sl_win = QSlider(Qt.Horizontal)
        self.sl_win.setMinimumWidth(260)
        self.sl_win.setRange(0, 44)
        self.lbl_win = label("W01", "muted")
        self.lbl_win.setMinimumWidth(150)
        self.pc_insp.add_control(self.lbl_win)
        self.pc_insp.add_control(self.sl_win)
        self.sl_win.valueChanged.connect(lambda _: self._refresh_inspector())
        v.addWidget(self.pc_insp)
        return scroll_page(w)

    def _flight_indices(self):
        d = self.data
        fid = self.cb_tflight.currentData()
        m = d.meta["test"]
        idx = np.flatnonzero((m["flight_id"] == fid).to_numpy())
        return idx[np.argsort(m["window_order"].to_numpy()[idx], kind="stable")]

    def _refresh_tracking(self):
        if self.data is None or self.cb_tflight.count() == 0 or not self.evals:
            return
        d = self.data
        preds = {k: e["y_pred"] for k, e in self.evals.items() if self.chk_tl[k].isChecked()}
        fid = self.cb_tflight.currentData()
        xa = self.cb_xaxis.currentData()
        self.pc_tl.canvas.setMinimumHeight(170 * max(1, len(preds)) + 80)
        self.pc_tl.draw(lambda f: core.plot_timeline(f, d.meta["test"], d.y["test"], preds, fid, xa))
        idx = self._flight_indices()
        self.sl_win.blockSignals(True)
        self.sl_win.setRange(0, max(0, len(idx) - 1))
        self.sl_win.blockSignals(False)
        self._refresh_inspector()

    def _refresh_inspector(self):
        if self.data is None or self.cb_tflight.count() == 0 or not self.evals:
            return
        d = self.data
        idx = self._flight_indices()
        if len(idx) == 0:
            return
        i = idx[min(self.sl_win.value(), len(idx) - 1)]
        meta = d.meta["test"].iloc[i]
        self.lbl_win.setText(f"{meta['sample_id']} · ends {meta['end_time_s']:.1f}s")
        probs = {k: e["probs"][i] for k, e in self.evals.items()}
        self.pc_insp.draw(lambda f: core.plot_window_inspector(f, d.X_raw["test"][i], int(d.y["test"][i]), probs,
                                                               meta["sample_id"]))

    # ═════════════════════════════════════════════════════════════════════════
    # PAGE 7 — Report: auto-written results + reflection, export everything
    # ═════════════════════════════════════════════════════════════════════════
    def _page_report(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(14)
        bar = QHBoxLayout()
        bar.addWidget(label("Auto-generated results, timing, minimum network and reflection answers — numbers update "
                            "with your runs.", "muted"))
        bar.addStretch(1)
        cp = button("⧉  Copy markdown")
        cp.clicked.connect(lambda: QGuiApplication.clipboard().setText(self._report_md()))
        self.btn_export = button("⤓  Export everything…", "primary")
        self.btn_export.clicked.connect(self.export_all)
        bar.addWidget(cp)
        bar.addWidget(self.btn_export)
        v.addLayout(bar)
        self.txt_report = QTextBrowser()
        self.txt_report.setOpenExternalLinks(True)
        v.addWidget(self.txt_report, 1)
        return w

    def _report_md(self):
        tgt = self.sp_target.value() / 100
        return core.reflection_markdown(self.evals, self.results, self.search_rows or None,
                                        tgt if self.search_rows else None)

    def _refresh_report(self):
        css = (f"body{{color:{T['text']};font-size:14px}} h2{{color:{T['accent']}}} h3{{color:{T['accent2']}}}"
               f" th{{color:{T['muted']};padding:6px 12px}} td{{padding:6px 12px}} code{{color:{T['accent2']}}}")
        self.txt_report.document().setDefaultStyleSheet(css)
        self.txt_report.setMarkdown(self._report_md())

    def export_all(self):
        if self.data is None:
            QMessageBox.information(self, "QUADLAB", "Load the dataset first.")
            return
        out = QFileDialog.getExistingDirectory(self, "Choose export folder", HERE)
        if not out:
            return
        out = os.path.join(out, "quadlab_results")
        tgt = self.sp_target.value() / 100
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            files = core.export_all(out, self.data, self.results, self.evals, self.search_rows or None,
                                    tgt if self.search_rows else None,
                                    [{k: v for k, v in r.items() if k != "color"} for r in self.run_log],
                                    self._arch_cfg(strict=False))
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        QApplication.restoreOverrideCursor()
        QMessageBox.information(self, "Export complete",
                                f"Saved {len(files)} figures plus metrics, timing, minimum-network search, experiment "
                                f"log, predictions, checkpoints and report.md to:\n{out}")

    # ── misc ─────────────────────────────────────────────────────────────────
    def _refresh_all_empty(self):
        if not self.evals:
            for pc, fn in ((self.pc_cmp, lambda f: core.plot_comparison(f, {})),
                           (self.pc_pcf, lambda f: core.plot_per_class_f1(f, {})),
                           (self.pc_cm, lambda f: core.plot_confusion(f, None, "")),
                           (self.pc_cmc, lambda f: core.plot_confusion_compare(f, {})),
                           (self.pc_time, lambda f: core.plot_training_time(f, {})),
                           (self.pc_time_train, lambda f: core.plot_training_time(f, {})),
                           (self.pc_live, lambda f: core.plot_history(f, {}, "lstm")),
                           (self.pc_tl, lambda f: core._empty(f, "Train models to build the tracking timeline")),
                           (self.pc_insp, lambda f: core._empty(f, "Train models to inspect individual windows"))):
                pc.draw(fn)
            self.tbl_metrics.setRowCount(0)
            self.tbl_pc.setRowCount(0)
            self.lbl_conf.setText("")
            self.lbl_winners.setText(f"<span style='color:{T['muted']}'>Train models to see the verdict.</span>")
        if not self.search_rows:
            self._refresh_search()
        if self.data is None:
            for pc in (self.pc_counts, self.pc_temporal, self.pc_prof, self.pc_overlap, self.pc_raw):
                pc.draw(lambda f: core._empty(f, "Load the dataset on the Overview page"))
        self._refresh_report()

    def closeEvent(self, ev):
        if self._worker:
            self._worker.stop()
        if self._thread:
            self._thread.quit()
            self._thread.wait(3000)
        super().closeEvent(ev)


def main():
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("QUADLAB")
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(QSS)
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    win = MainWindow(args[0] if args else None, args[1] if len(args) > 1 else None)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
