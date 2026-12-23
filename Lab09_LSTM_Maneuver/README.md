# QUADLAB: Quadcopter Temporal Maneuver Recognition

**Intelligent Systems Lab, Option-1: Temporal Maneuver Recognition and Tracking of a Quadcopter Using an LSTM**

QUADLAB is a desktop application (PySide6 + PyTorch). It runs the whole lab from one window:

- load and check the supplied data
- explore why time history matters
- set the **number of neurons (perceptrons) in each hidden layer** and retrain
- watch the losses live and time every model
- find the **minimum network** that still reaches a target accuracy
- compare the models' confusion matrices to see **which model estimates each maneuver best**
- read every accuracy plot with **error bars** (95% bootstrap confidence intervals, or mean ± sd over repeated seeds)
- track predictions along each test flight
- export every figure, table, checkpoint and a written report

The scripts never generate new data and never re-split it. The supplied CSVs and the fixed flight-level split are used exactly as the lab manual requires.

---

## Contents
1. [Theory: what the three models are](#1-theory-what-the-three-models-are)
2. [Installation and running](#2-installation-and-running)
3. [Files in this package](#3-files-in-this-package)
4. [Screen-by-screen guide (what each part shows)](#4-screen-by-screen-guide)
5. [Code map: `quad_lab_core.py`](#5-code-map-quad_lab_corepy)
6. [Code map: `quad_lab_gui.py`](#6-code-map-quad_lab_guipy)
7. [Lab-manual requirement → where it is satisfied](#7-lab-manual-requirement--where-it-is-satisfied)
8. [Exported files](#8-exported-files)
9. [How to do the common tasks](#9-how-to-do-the-common-tasks)
10. [Troubleshooting](#10-troubleshooting)
11. [Error bars: what they mean](#11-error-bars-what-they-mean)

---

## 1. Theory: what the three models are

This follows the classroom whiteboard (MLP / CNN / RNN-LSTM):

| Model | Whiteboard idea | Input given to the network | Can it use time? |
|---|---|---|---|
| **Current-state MLP (ANN)** | `DATUM → OUTPUT`. Can't capture temporal correlations. | One datum, the newest observation `t19`: `[x, y, z, ẋ, ẏ, ż, φ, θ, ψ, p, q, r]` = 12 numbers | ✗ No: it sees only *now* |
| **Flattened MLP** | `DATUM₁ … DATUM₂₀` stacked into one long vector → MLP → `OUTPUT` | 20 × 12 = **240** numbers at once | ✓ Yes: each time step has a fixed position in the vector |
| **LSTM (RNN)** | `SEQUENCE OF DATUM → OUTPUT`. Captures temporal correlations (e.g. a time-dependent quadcopter or missile trajectory). | The sequence `(20, 12)`, read one step at a time | ✓ Yes: through its memory `h_t`, `c_t` |
| CNN | `DATA → OUTPUT`. Captures spatial correlations (e.g. image data). | not used in this lab | — |

**Why history matters here:** each label (STRAIGHT, TURN_ENTRY, STEADY_TURN, TURN_EXIT, S_TURN) describes how yaw rate and bank angle **evolve over 2 seconds**. Entry rises, a steady turn stays level, an exit falls, and an S-turn changes sign. A single snapshot cannot show a trend. So the current-state MLP is expected to reach only about 40%, and the two history-based models about 94–97%.

---

## 2. Installation and running

```bash
pip install -r requirements.txt          # PySide6, torch, numpy, pandas, scikit-learn, matplotlib
```

The data files `quadcopter_option1_sequences.csv` and `quadcopter_option1_raw_flights.csv` are in this folder, and the app finds them on its own. The saved figures and tables from the reported run are in `results/`. If they are elsewhere, use **Browse…** on the Overview page.

**GUI:**
```bash
python quad_lab_gui.py
```

**Headless / command line** (no window; trains, evaluates and exports everything):
```bash
python quad_lab_gui.py --cli --out results
python quad_lab_gui.py --cli --mlp-hidden "64,32" --flat-hidden 16 --lstm-hidden 16 --out results_custom
python quad_lab_gui.py --cli --min-search 0,1,2,4,8,16,32,64 --target 0.90 --out results_min
python quad_lab_gui.py --cli --repeats 5 --out results_seeds        # error bars = mean ± sd over 5 seeds
```

| CLI flag | Meaning | Default |
|---|---|---|
| `--seq`, `--raw` | CSV paths (detected automatically if omitted) | auto |
| `--models` | which models to train | `mlp,flat,lstm` |
| `--mlp-hidden` | neurons per hidden layer of the current-state MLP, comma-separated | `32` (lab spec) |
| `--flat-hidden` | neurons per hidden layer of the flattened MLP | `64` |
| `--lstm-hidden`, `--lstm-layers` | LSTM hidden units / stacked layers | `32`, `1` (lab spec) |
| `--min-search` | hidden sizes to sweep for the minimum-network search | off |
| `--target` | validation accuracy the minimum network must reach | `0.90` |
| `--seed` | random seed | `42` |
| `--repeats` | train each model N times (seeds seed … seed+N−1) → mean ± sd error bars | `1` |

---

## 3. Files in this package

| File | Role |
|---|---|
| `quad_lab_core.py` | **All computation, no GUI code**: data loading and checks, scaling, model definitions, training loop, timing, minimum-network search, metrics, every plot, the report text and export. It can be imported in a Jupyter notebook. |
| `quad_lab_gui.py` | **The desktop interface** (PySide6) plus the `--cli` entry point. It only calls functions in the core. |
| `requirements.txt` | Python packages |
| `README.md` | This document |

The split keeps the science in one place. Every figure in the GUI is drawn by the same core function that writes the exported PNG, so what you see is what you submit.

---

## 4. Screen-by-screen guide

The left sidebar has seven pages. The pills at the top right show data status, how many models have been evaluated, and whether PyTorch is installed.

### Page 1 — Overview
| Part | What it shows / does |
|---|---|
| **Hero card** | The CSV paths, **Browse…** buttons and **Load dataset**. |
| **Stat cards** | Number of labelled sequences (1,800), flights (40; 28/6/6), window size (20 × 12) and the class balance. |
| **Integrity checks** | ✓/✗ for: the shapes `X_train (1260,20,12)`, `X_validation (270,20,12)`, `X_test (270,20,12)`; each flight belonging to exactly one split (no leakage); the class_id ↔ label mapping; no NaN values; the scaler being fitted on training data only. |
| **Class counts per split** | The class-count table required by the submission checklist. |
| **Class balance chart** | Bar chart of the same counts. |
| **Label semantics** | What each of the five labels means over the window. |

### Page 2 — Explore data
| Tab | What it shows |
|---|---|
| **Temporal examples** | One sequence per class: roll and yaw rate *r* over the 20 steps, from ○ oldest to ● newest. You can choose the split and the example number. *(Required figure 4.)* |
| **\|r\| profiles** | The mean absolute yaw-rate curve per class (±1 sd). It shows the rising / level / falling / dipping patterns. |
| **Final-observation overlap** | Histograms of the *final* \|r\| and \|roll\| for the four turning classes. They overlap heavily, which is why one snapshot is not enough. |
| **Raw flights** | The ground track (x–y) of any flight coloured by maneuver, plus *r* and roll versus time. Grey marks the 0.5 s TRANSITION bridges. |

### Page 3 — Architecture & Train  ⭐ (neurons per layer, retraining, timing)
**Left column**

| Part | What it does |
|---|---|
| **Network architecture** | A checkbox and an editor for each model. **MLP and Flattened MLP:** type the neurons per hidden layer as a comma-separated list. `32` = one layer of 32; `64, 32` = two layers; `128, 64, 32` = three layers; `0` = no hidden layer (a purely linear classifier). **LSTM:** hidden units (1–512) and stacked layers (1–4). Under each editor a live line shows the resulting architecture (`12 → 64 → 32 → 5`), the **exact trainable parameter count**, and a badge: **✓ lab spec** or **⚠ differs from lab spec**. Invalid input is outlined in red. |
| **Presets** | *Lab spec* (MLP 32, Flat 64, LSTM 32×1), *Small* (8 / 16 / 8), *Large* (128,64 / 256,128 / 64), *Deep LSTM* (2 LSTM layers). |
| **Training protocol** | Learning rate, batch size, max epochs, patience, seed, **Repeats (seeds) for error bars** and GPU. A status line shows **✓ protocol matches the lab manual**, or lists every deviation (red if it is likely to under-train). These default to the lab manual's values (Repeats = 1), and *Reset* restores them. With Repeats = N, every model is trained N times with seeds `seed … seed+N−1`. The first seed's model is the one shown in the confusion matrices and timelines; all N runs feed the mean ± sd error bars. |
| **Run** | **Train & evaluate** trains the ticked models with the current architecture. Change the neurons and press it again to **retrain**. **Stop** cancels cleanly. The progress bar shows model and epoch. A live **⏱ stopwatch** counts the total time and the current model's time. When each model finishes, its **training time, epoch count and ms per epoch** are listed. |

**Right column, tabs**

| Tab | What it shows |
|---|---|
| **Live loss** | Training and validation cross-entropy per epoch, redrawn after every epoch, with validation accuracy on the right axis and a shaded **95% confidence band** around it. The ◯ marks the best-validation epoch, whose weights are restored before testing. *(Required figure 1.)* |
| **Network diagram** | A neuron-level drawing of every selected network. It **updates as you type**. MLPs are drawn as input → hidden → output columns, with "⋮" when a layer has more than 8 neurons. The output neurons are coloured by class. The current-state MLP's input is shown as a single datum; the flattened MLP's as datum 1…20 stacked. The LSTM is unrolled over t00…t19, with h_t and c_t carried from cell to cell, then Linear(H → 5). Each title shows the architecture and the parameter count. |
| **Training time** | Bars of total wall-clock training time per model (labelled with epochs and ms/epoch; **± 1 sd error bars across seeds** when Repeats ≥ 2), and cumulative time versus epoch with the best epoch marked. |

**Training log** (bottom): every epoch's losses, validation accuracy, patience counter and **epoch time in ms**. After each model: the stopping reason, the restored epoch, parameters, training time, test inference time and test metrics.

### Page 4 — Minimum network  ⭐ (show minimum network)
This answers: *what is the smallest network that still recognises the maneuvers?*

| Part | What it does / shows |
|---|---|
| **Controls** | Which models to search; the **hidden sizes to try** (default `0,1,2,4,8,16,32,64`; for the MLPs, 0 = no hidden layer); the **target validation accuracy** (default 90%). **Find minimum network** trains every (model, size) pair with the full protocol. There is also Stop, a progress bar and a stopwatch. |
| **Minimum stat cards** | For each model: the parameter count of the smallest network meeting the target, its architecture, and its validation / test accuracy and training time. If no size reached the target, the card shows "not reached" with the best size tried. |
| **Network size vs accuracy** | Left: accuracy versus parameter count (log scale). Solid lines are validation, with **95% Wilson-interval error bars** (n = 270 validation windows); dotted lines are test. Point labels give the hidden size, the dashed line is the target, and ★ marks the **minimum network** for each model. Right: the training time of each size. |
| **Minimum networks** | Neuron-level diagrams of the winning minimal networks. |
| **All tried networks** | A table of every network trained, with params, validation/test accuracy, F1, epochs, time and ✓/✗/★ against the target. |
| **Use minimum sizes in Train** | Copies the minimal sizes into the architecture editors on page 3, so you can retrain them and see their full results. |

**Rule used:** the minimum network is the one with the *fewest trainable parameters* whose *best validation accuracy* is at or above the target. The test set is **never** used for this choice (no test leakage); it is only reported. You can move the target and the result updates instantly without retraining. The search uses one hidden layer per model so that "size" means one number; deeper variants can still be trained by hand on page 3.

### Page 5 — Results  ⭐ (which model/maneuver is estimated best, training time)
| Part | What it shows |
|---|---|
| **Test-set metrics table** | For each model: architecture, params, **accuracy and macro-F1 with their uncertainty** (`0.9556 [0.930–0.978]` = point estimate [95% bootstrap CI], or `0.9496 ± 0.0125` = mean ± sd over seeds), macro precision, macro recall, best epoch, epochs run, **training time** (the fastest model in green), **ms per epoch** and **test inference time**. The best macro-F1 is in green. |
| **Which model estimates each maneuver best?** | All models' **row-normalised confusion matrices side by side**. A **green frame** on a diagonal cell means that model has the highest recall for that maneuver. Each panel title gives accuracy, F1 and "best on N/5 maneuvers". Below each panel are its **easiest and hardest maneuvers**. The right panel is a recall table (maneuvers × models) with **★ on the winner** of each row and **±** the half-width of each recall's uncertainty, so you can see whether a "win" is clear or within the noise. The heading names the **overall winner** (highest macro-F1). |
| **Verdict per maneuver** | The same result in words, e.g. "TURN_EXIT best estimated by LSTM network (recall 0.98)", plus the overall winner. |
| **Model comparison** | Test accuracy and macro-F1 bars **with error bars**, and the chance level at 0.20. The **error-bar selector** in the card header chooses *auto*, *95% bootstrap CI*, *mean ± 1 sd over seeds* or *none*; the chart subtitle always states which one is drawn. *(Required figure 3.)* |
| **Per-class F1** | Grouped bars per maneuver **with error bars** (same setting). You can see that the four turning classes are where history helps, and that the current-state MLP's bars are both low and wide. |
| **Confusion matrix (single model)** | The 5×5 matrix in the fixed class order, as counts or row-normalised, for any model. *(Required figure 2.)* |
| **Per-class report** | Precision, recall, F1 (**with its 95% CI**) and support per class plus the macro average; the **best and worst estimated maneuver**; and the most frequent confusions (e.g. "19× TURN_ENTRY → STEADY_TURN"). |
| **Training time** | The same timing figure as on page 3. |
| **Experiment log** | **Every run in the session**: run number, model, architecture, params, seed(s), epochs, training time, accuracy **with its error** and macro-F1. Change the neurons per layer, retrain, and compare the runs here. |

### Page 6 — Tracking
| Part | What it shows |
|---|---|
| **Flight timeline** | For any test flight: the true maneuver (thick grey step line) and each model's prediction per 2-s window, sorted by `window_order`. Correct predictions are dots; wrong ones are red ✕ with a line to the true class. Each row is titled with that model's per-flight accuracy. The x-axis can be end time or window order. *(Required figure 5.)* |
| **Window inspector** | Use the slider to step through the flight's windows. It shows roll and *r* for that window and every model's softmax probabilities, with the true class in bold. |

### Page 7 — Report
An auto-written markdown report: a results table with **architecture, params and training time**; **which model estimates each maneuver best** and each model's easiest/hardest maneuver; the **minimum networks** (if a search was run); answers to all five **reflection questions** using your actual numbers; and the limitations. **Copy markdown** copies it to the clipboard. **Export everything…** writes all artefacts (section 8).

Every plot card has a **⤓ PNG** button that saves that single figure at high resolution.

---

## 5. Code map: `quad_lab_core.py`

Sections are tagged `[C1]…[C10]` in the source. Search for the tag.

| Tag | Section | Key functions / classes | What it does |
|---|---|---|---|
| **[C1]** | Constants | `FEATURES`, `CLASS_NAMES`, `META_COLS`, `SEQ_COLS`, `SPLITS`, `MODEL_LABELS` | The fixed feature order `x…r`, the class order 0–4, the 8 metadata columns (never model inputs) and the 240 feature column names `t00_x … t19_r`. |
| **[C2]** | Visual theme | `THEME`, `CLASS_COLORS`, `MODEL_COLORS`, `apply_mpl_theme()` | One dark palette shared by the GUI and the exported PNGs. Each class and each model has a fixed colour everywhere. |
| **[C3]** | Data | `LabData`, `load_lab_data()`, `autodetect_files()` | Reads the CSV, checks the columns, takes each split **as supplied**, reshapes rows to `(N, 20, 12)`, keeps the metadata *beside* X, runs the integrity checks, fits `StandardScaler` **on training time-steps only** (`reshape(-1, 12)`) and applies it to all splits. |
| **[C4]** | Architecture + models | `TrainConfig`, `LAB_SPEC`, `parse_hidden()`, `layer_sizes()`, `count_params()`, `arch_string()`, `is_lab_spec()`, `build_model()` | `TrainConfig` holds the protocol **and the neurons per hidden layer** (`mlp_hidden`, `flat_hidden`, `lstm_hidden`, `lstm_layers`). `parse_hidden("64, 32") → (64, 32)`. `count_params()` computes the exact PyTorch parameter count before training (LSTM: `4H(in+H)+8H` per layer). `build_model()` creates `CurrentStateMLP` (uses `x[:, -1, :]`), `FlattenedSequenceMLP` (flattens to 240) or `ManeuverLSTM` (`nn.LSTM(batch_first=True)` → `Linear(H, 5)` on the last time step; h₀ = c₀ = 0 for every sequence). All three take the same `(B, 20, 12)` tensor, so the comparison is fair. |
| **[C5]** | Training + timing | `TrainResult`, `train_model()`, `predict_proba()`, `timed_predict()` | Seeds Python, NumPy and PyTorch; uses a DataLoader with seeded shuffling; Adam; `CrossEntropyLoss` on raw logits. After each epoch it computes validation loss and accuracy, **times the epoch**, and copies the weights when validation loss improves. It stops after `patience` epochs without improvement and **restores the best weights**. `TrainResult` stores the history, best epoch, `seconds` (total), `epoch_times`, `sec_per_epoch`, `infer_ms`, params and the architecture string. Softmax is used only for reported probabilities. |
| **[C6]** | Minimum network | `cfg_with_size()`, `min_network_search()`, `find_minimum()`, `cfg_from_minimum()` | Trains each model with one hidden layer of each requested size and records params, best validation accuracy, test accuracy/F1 and time. `find_minimum()` returns, per model, the fewest-parameter network whose **validation** accuracy ≥ target. |
| **[C7]** | Evaluation + uncertainty | `evaluate()`, `top_confusions()`, `bootstrap_ci()`, `wilson_interval()`, `attach_seed_runs()`, `resolve_err_mode()`, `metric_with_error()`, `format_with_error()` | Accuracy, macro P/R/F1, per-class P/R/F1/support, and the 5×5 confusion matrix in fixed order; also the largest off-diagonal confusions. **Error bars:** `bootstrap_ci` resamples the test windows 2000 times (vectorised: each resample is a row of multinomial counts, so every statistic is one matrix product, ≈ 25 ms) and returns 95% percentile intervals for accuracy, macro-F1, per-class F1 and recall. `wilson_interval` gives the analytic 95% interval for an accuracy on n samples (used for the validation curves). `attach_seed_runs` stores per-seed scores when Repeats ≥ 2. `metric_with_error` returns (centre, lower error, upper error) for any metric under the chosen error-bar mode. |
| **[C8]** | Lab figures (accuracy plots take `err_mode`) | `plot_class_counts`, `plot_temporal_examples`, `plot_yaw_profiles`, `plot_final_overlap`, `plot_raw_flight`, `plot_history`, `plot_confusion`, `plot_comparison`, `plot_per_class_f1`, `plot_timeline`, `plot_window_inspector` | Each draws onto a matplotlib `Figure` passed in, so it works in the GUI, for export and in notebooks. |
| **[C9]** | New figures | `plot_architecture` (uses `_draw_mlp` / `_draw_lstm`), `plot_confusion_compare`, `class_winners`, `plot_training_time`, `plot_min_network` | Network diagrams; side-by-side confusion matrices with per-maneuver winners; training-time bars and curves; size-versus-accuracy with ★ minimum. |
| **[C10]** | Report + export | `reflection_markdown()`, `predictions_frame()`, `export_all()` | Builds the report (results with architecture and time, per-maneuver winners, minimum networks, the five reflection answers). `export_all()` writes every figure, CSV, JSON and checkpoint. |

---

## 6. Code map: `quad_lab_gui.py`

| Tag / section | What it contains |
|---|---|
| **[CLI]** `run_cli()` | Headless pipeline with the architecture and min-search flags. Runs before any Qt import, so it works on servers without a display. |
| **[GUI-1]** | Qt imports and the **style sheet (`QSS`)**: dark navy theme, gradient sidebar and buttons, rounded cards, styled tables, tabs, sliders and scrollbars. |
| **[GUI-2]** | Reusable widgets: `Card` (rounded panel), `PlotCard` (card + embedded matplotlib canvas + header controls + ⤓ PNG), `StatCard` (big number with a coloured bar), `Pill` (status badge), and the table helpers `make_table`, `set_cell`, `fit_table_height`. |
| **[GUI-3]** `JobWorker` | Runs a training or search job inside a `QThread`, so the window never freezes. It talks to the UI only through Qt signals (`progress`, `log`, `failed`, `finished`). It sets a small number of CPU threads for these small networks and supports a cooperative **Stop**. `HIDDEN_RE` validates the neuron lists; `PRESETS` holds the preset architectures. |
| **[GUI-4]** `MainWindow` | Sidebar, top pills and a `QStackedWidget` of seven pages, each built by a `_page_*` method: |
| PAGE 1 `_page_overview`, `load_data` | File pickers, checks, class counts. |
| PAGE 2 `_page_explore`, `_refresh_explore` | The four exploration tabs. |
| PAGE 3 `_page_train` | Architecture editors (`ed_hidden`, `sp_lstm_h`, `sp_lstm_l`), `_on_arch_changed` (live param count / spec badge / diagram), `_arch_cfg` (builds `TrainConfig` from the editors), `_apply_preset`, `start_training` → job → `_on_train_progress` (epoch updates, live plot, timing list, experiment-log entry). `_start_job`, `_set_busy`, `stop_job`, `_update_clock` (stopwatch) and `_on_thread_finished` are shared by both jobs. |
| PAGE 4 `_page_search` | `start_search` → `core.min_network_search` in the worker; `_on_search_progress` (one table row per trained network); `_refresh_search` (stat cards, plots, table; recomputes instantly when the target changes); `_use_minimum` (copies the sizes to page 3). |
| PAGE 5 `_page_results` | `_refresh_results` (metrics table with times, confusion comparison, verdict text, charts, timing), `_refresh_cm` (single-model matrix + per-class table + best/worst maneuver), `_refresh_runs` / `_clear_runs` (experiment log). |
| PAGE 6 `_page_tracking` | `_refresh_tracking` (timeline), `_refresh_inspector` (window slider + probabilities). |
| PAGE 7 `_page_report` | `_report_md`, `_refresh_report`, and `export_all` (calls `core.export_all`). |
| `main()` | High-DPI policy, Fusion style, style sheet, window launch. |

---

## 7. Lab-manual requirement → where it is satisfied

| Requirement (manual section) | Where |
|---|---|
| Read the supplied CSV; no regenerated data, no re-split (§3, §4.3) | `load_lab_data` [C3]; checks on page 1 |
| Shapes `(1260,20,12)`, `(270,20,12)`, `(270,20,12)` printed (§11) | Page 1 integrity checks; training log; CLI output |
| Metadata excluded from X (§4.2) | `load_lab_data` keeps `meta` separately |
| Scaler fitted on training data only (§6.1) | `load_lab_data` [C3] |
| LSTM 12→32, 1 layer, batch_first, last step → Linear(32,5) (§6.2) | `build_model` [C4], default `LAB_SPEC` (badge "✓ lab spec") |
| Zero initial h/c for each sequence (§6.2) | `ManeuverLSTM.forward` (PyTorch default zeros) |
| Adam 1e-3, batch 64, ≤30 epochs, early stopping patience 4, restore best (§7) | `train_model` [C5] |
| Seeds set (§7) | `set_seeds` [C4] |
| Current-observation MLP baseline 12→32→5 (§8) | `CurrentStateMLP` [C4] |
| Optional flattened-sequence MLP (§8) | `FlattenedSequenceMLP` [C4] |
| Accuracy, macro P/R/F1, per-class metrics, 5×5 matrix (§9) | `evaluate` [C7]; page 5 |
| Figures 1–5 (§9) | `plot_history`, `plot_confusion`, `plot_comparison`, `plot_temporal_examples`, `plot_timeline` [C8] |
| Reflection questions (§11) | `reflection_markdown` [C10]; page 7 |
| **Extra (instructor request):** neurons per layer editable + retrain | Page 3; `TrainConfig`, `parse_hidden`, `build_model` |
| **Extra:** show the minimum network | Page 4; [C6] + `plot_min_network`, `plot_architecture` |
| **Extra:** confusion matrix shows which model / maneuver is estimated best | Page 5; `plot_confusion_compare`, `class_winners` [C9] |
| **Extra:** show training time | Page 3 stopwatch, log and timing tab; page 5 table and figure; `TrainResult.seconds / epoch_times` |

---

## 8. Exported files

**Export everything…** (or the CLI) creates the folder `quadlab_results/` containing:

| File | Content |
|---|---|
| `00_class_counts.png`, `class_counts.csv` | Class balance per split |
| `00b_network_architectures.png` | Diagrams of the current architectures |
| `01_training_history_<model>.png` | Loss curves with the best epoch marked |
| `01b_training_time.png` | Training-time comparison |
| `02_confusion_<model>_counts.png` / `_normalised.png`, `confusion_<model>.csv` | Confusion matrix per model |
| `02b_confusion_comparison.png` | Side-by-side matrices with the best model per maneuver |
| `03_model_comparison.png`, `03b_per_class_f1.png` | Accuracy / macro-F1 bars; per-class F1 |
| `04_temporal_examples.png`, `04b_yaw_rate_profiles.png`, `04c_final_observation_overlap.png` | Data figures |
| `05_timeline_<flight>.png` | One tracking timeline per test flight |
| `06_min_network_search.png`, `06b_minimum_networks.png`, `min_network_search.csv` | Minimum-network results (if a search was run) |
| `metrics_summary.csv` | Per model: architecture, params, accuracy, macro P/R/F1, best epoch, epochs, **train seconds, sec/epoch, test inference ms**, **95% CI bounds** (`acc_ci95_lo/hi`, `f1_ci95_lo/hi`), and with repeats `n_seeds`, `acc_seed_mean/sd`, `f1_seed_mean/sd` |
| `per_class_<model>.csv` | Per-class precision / recall / F1 / support |
| `test_predictions.csv` | Every test window: true label, each model's prediction and confidence |
| `experiment_log.csv` | Every run made in the session |
| `training_history.json` | Losses, accuracies, epoch times and architecture per model |
| `scaler_train_only.json` | Training-set mean / std per feature |
| `<model>_best_val_checkpoint.pt` | Restored best-validation weights (PyTorch `state_dict`) |
| `report.md` | The full written report with the reflection answers |

---

## 9. How to do the common tasks

**Run the required lab:** load the data (page 1) → page 3: keep *Lab spec* → **Train & evaluate** → page 5 for the results → page 6 for a timeline → page 7: **Export everything**.

**Change the number of perceptrons and train again:** on page 3 type e.g. `64, 32` for the MLP or set LSTM units to `16`, and watch the parameter count and diagram update. Press **Train & evaluate** again. Compare runs in the **Experiment log** on page 5.

**Find and show the minimum network:** on page 4, set the sizes and target, then **Find minimum network**. Read the ★ in the plot, the stat cards and the *Minimum networks* diagram. Optionally press **Use minimum sizes in Train** and retrain them on page 3.

**See which model and which maneuver are estimated best:** page 5, the *Which model estimates each maneuver best?* panel (green frames / ★) and the *Verdict per maneuver* card. The single-model card lists the easiest and hardest maneuvers.

**Put error bars on the accuracy plots:** they are on by default (95% bootstrap CI). For training-variability bars, set **Repeats (seeds)** to e.g. 5 on page 3, train, and the plots switch to mean ± 1 sd automatically (or choose the mode in the selector on the *Model comparison* card).

**See training time:** page 3 (stopwatch, per-model times, *Training time* tab, ms per epoch in the log) or page 5 (*Train time*, *ms / epoch* and *Test infer.* columns, and the timing figure).

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| **All models near 20–35% (chance level)** | The networks barely trained. Check the **Training protocol** card: a red "⚠ likely to under-train" line lists any value that differs from the lab spec (e.g. max epochs 1, lr 0.00001). Press **Reset protocol to lab spec** and the **Lab spec** preset, then train again. The app now asks before training with such settings and warns if a history model ends below 50%. Number boxes no longer change when the mouse wheel passes over them while scrolling; click a box first to use the wheel. |
| Choosing "mean ± 1 sd over seeds" changes nothing | That mode needs several runs per model: set **Repeats (seeds)** to 3–5 and train again. Until then the charts show the bootstrap CI, and the title says so. |
| Pill shows "PyTorch missing" | `pip install torch` (the CPU build is enough). |
| `ModuleNotFoundError: PySide6` | `pip install PySide6`, or run headless with `--cli`. |
| The data doesn't load automatically | The CSV names must contain `sequences` / `raw_flights`; otherwise use **Browse…**. |
| A red outline on an architecture box | Use only numbers and commas, e.g. `64, 32`. |
| Results differ slightly from the manual's (41% / 94% / 97%) | Expected. Seeds, library versions and early stopping change scores slightly. The manual says these are not grading thresholds. |
| Error bars look very small or very large | Bootstrap CIs reflect the 270 test windows; seed sd reflects training randomness. With Repeats = 2 the sd is itself very uncertain, so use 5 or more. |
| Training feels slow | Larger LSTMs and long minimum-network sweeps take longer on CPU. Tick fewer models or sizes, or enable the GPU. |

*The data is synthetic and for teaching. The results do not show that the models would work on a real quadcopter.*

---

## 11. Error bars: what they mean

Every accuracy-type plot carries an error bar, and its subtitle says which kind:

| Mode | How it is computed | What it answers | Where it is used |
|---|---|---|---|
| **95% bootstrap CI** (default when Repeats = 1) | Resample the 270 test windows with replacement 2000 times, recompute the metric each time, and take the 2.5th–97.5th percentiles. | *How much could this score move if we had a different set of test windows of the same kind?* (sampling uncertainty of the test set) | Model comparison, per-class F1, metrics table, per-class report, recall table |
| **Mean ± 1 sd over seeds** (auto when Repeats ≥ 2) | Train the same architecture N times with different seeds; the bar height is the mean and the error bar the standard deviation. | *How much does the result depend on random initialisation and shuffling?* (training variability) | Same plots, plus training time |
| **95% Wilson interval** | Analytic binomial interval for an accuracy on n = 270 validation windows. | Uncertainty of each validation accuracy | Minimum-network curve, live validation-accuracy band |

**Reading them:** if two models' bars overlap a lot, the difference between them is not convincing. For example, the flattened MLP and the LSTM usually overlap, while both are far above the current-state MLP. Test windows from the same flight are correlated, so the bootstrap CI is somewhat optimistic; treat it as a lower bound on the real uncertainty. Seed repeats show a different, complementary source of variation.
