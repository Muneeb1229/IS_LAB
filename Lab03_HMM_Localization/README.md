# HMM Localization Lab — AIMA Figure 15.8

A **desktop teaching simulator** for robot localization in a grid maze using a Hidden Markov Model (HMM), the forward filtering algorithm, and Viterbi decoding. The experiment plots (a) the average Manhattan localization error and (b) the fraction of matching states in the Viterbi path for **400 independent trajectories** per ε, as in the textbook figure supplied with the assignment.

## Installation & launch

**Python 3.10+**; only `numpy` and `matplotlib` are third-party dependencies. `tkinter` normally comes bundled with the Windows Python installer (on Linux, install your OS's `python3-tk` package).

### Windows / VS Code (recommended)

Open this extracted folder in VS Code, open **Terminal → New Terminal**, then run:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

If PowerShell blocks activation, do not change security settings; use the venv interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

In VS Code: **Ctrl+Shift+P → Python: Select Interpreter → `.venv\Scripts\python.exe`**.

**Important for MSYS64 users:** if you previously ran `C:\msys64\ucrt64\bin\python.exe` and encountered `No module named numpy`, that interpreter has different installed packages. Launch with the same `.venv` Python used for installation, or explicitly install `numpy`/`matplotlib` for whichever interpreter you choose. Avoid mixing `pip` from one Python with another Python executable.

### Ubuntu 22.04+ / Python 3

```bash
sudo apt install python3-tk python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

## How to use

1. On **Live Run**, pick ε (0–0.30), seed, and scans. Click **Step** once per observation or **Play** for animation. **Pause**, **Reset** (same trajectory), or **New Run** (reinitialize from seed) as needed. Change the seed for a different run; pressing New Run with the *same* seed produces the *same* run.
2. The blue **circle** is the actual location; the red **X** is the filtering argmax; the blue solid line is reality, the yellow dashed line is the **current prefix's Viterbi path**. Heatmap intensity is the current normalized belief. A white double-headed arrow appears whenever actual and estimated positions differ.
3. The path table's `VITERBI` row contains the **best path for the current prefix**, not a cut-off from the eventual 40-step solution. `MATCH (1/0)` compares that path to the actual history.
4. Click **Run 400 Monte-Carlo** (or **Run all five ε values** on the second tab). Change runs from 400 for quick experiments. The worker runs in the background; the GUI remains interactive. **Cancel** interrupts at the next batch step. Export the result as PNG or CSV.
5. On **Sensor Model Explorer**, click a traversable cell, choose an observation such as `1010`, and inspect all 16 Hamming-distance probabilities and the map of sensor likelihood across the maze.
6. **Load maze (.txt)** supports an arbitrary rectangular grid using `#` for blocked cells and `.` for free cells. Free cells must have at least one legal free neighbor (as the robot always moves).

## Assumptions and textbook comparison

- **Default layout:** based on the photographed 4×16 maze with **42 free cells** and 22 walls. Two nearby free/wall placements were exchanged to make the maze connected and remove an isolated cell. This is an **AIMA-style reconstruction**, not a claim that we know the book's original experiment's hidden map, random seeds, or movement policy. An 8×16 map is *not* used because the supplied maze drawing itself has 4×16 cells. Custom 8×16 layouts are supported by the text loader.
- **Time indexing / first scan:** `X₁` is selected uniformly from free cells. `e₁` is measured at `X₁`, and the robot moves once **between** observations, so there are 39 moves for 40 scans. Therefore, `f₁ ∝ prior × O(e₁)` and `viterbi(e₁)[0] = argmax(prior × O(e₁))`. For subsequent times, **predict via T** then **update with O** and normalize. This resolves the prompt's conflict between “sample starting cell,” the first-step Viterbi acceptance test, and a transition before every observation.
- **Move model:** from each cell, choose **only** among free N/E/W/S neighbors, uniformly (`1 / degree`). No “stay” action, wall collision, rotation, or other motion error. The original AIMA experimental conditions may use different dynamics. Therefore, **do not expect numerical equality** with the photographed plot; the lab plots genuine measurements from the model explicitly requested. In particular, a connected 42-cell maze with wall-sensing observations can yield much lower final localization errors than the printed curves. The **qualitative trend**, not exact plotted ordinate values, is the comparison target.
- **Observation order is [N,E,W,S]** (not N,E,S,W); `1` means wall; outside the grid means wall. Bit flips are independent and each occurs with probability ε.
- **Localization estimate:** deterministic `argmax` belief, with the first state winning ties. Localization metric = Manhattan distance from true cell. No optional belief-weighted metric is implemented: the figure uses argmax Manhattan error.
- **Viterbi paths:** dynamic programming is carried forward in log space; **fresh backtracking at every observation prefix** is mathematically identical to running the DP over each prefix from scratch, without the unnecessary repeated DP work. The path accuracy `t⁻¹ Σᵢ 1[AP[i]=CP[i]]` is recomputed for each t, including retrospective changes to previous estimated cells.
- **Statistics:** each ε uses independent random trajectories and noise; each curve is the arithmetic mean across the requested number of runs, with `t=1,…,40` by default. Short Monte-Carlo curves may fluctuate rather than be strictly monotone. Small ε generally yields faster localization and higher Viterbi path accuracy.
- **ε = 0:** likelihoods for impossible evidence are zero; `np.errstate` converts their logs to `−∞`. Observations sampled from the same model always retain a feasible filtering/Viterbi path, so no artificial fallback to a uniform belief is used.

## Concepts → whiteboard → code

| Concept in photos | Function / array in project | Meaning |
|---|---|---|
| 42 possible states; walls / boundary | `Maze` in `model.py` | Maps cell coordinate ↔ hidden-state index; builds wall bits |
| Transition probabilities (uniform free neighbor) | `build_transition_matrix` in `model.py` | Row-stochastic `T[i,j]` |
| Four sensor bits, ε, Hamming distance | `build_sensor_vectors` in `model.py` | `P(e\|x) = (1−ε)^(4−d) ε^d` |
| Instructor's **16×1 vector** per observation | `O[e]` in `build_sensor_vectors` | One likelihood for each state (42×1 for this maze; **16** possible evidence vectors). The board's general vector is *n×1*, not always 16×1. |
| Predict → update → normalize | `forward_filter_step` in `inference.py` | `prediction = T.T @ f`, `posterior ∝ O[e] * prediction` |
| Estimated vs actual position error | `manhattan_error` in `inference.py` | `abs(r_est−r_real) + abs(c_est−c_real)` |
| Most-likely path, compare 1/0 matching flags | `ViterbiTracker`, `viterbi_prefix`, `path_accuracy` in `inference.py` | Log-domain max-product with prefix backtracking |
| Run many trajectories; average both metrics | `monte_carlo` in `experiments.py` | Vectorized across runs; one curve for each ε |
| Plots, slider, live truth and estimate | `SimulatorApp` in `gui.py` | Tabbed Tkinter GUI with embedded Matplotlib |

## Modules

- **`config.py`** — centralized experiment defaults, plotting styles, and reconstructed maze.
- **`model.py`** — grid validation, state indexes, transition probabilities, observation vectors, sampling.
- **`inference.py`** — HMM filtering, log-domain Viterbi and prefix decoding, Manhattan and path metrics.
- **`experiments.py`** — batched Monte-Carlo inference, progress and cancellation support.
- **`gui.py`** — all Tkinter widgets, Matplotlib plots, worker-to-GUI queue.
- **`main.py`** — program entry point.
- **`tests.py`** — automated checks for normalization, t=1 Viterbi, feasibility at ε=0, prefix behavior, reproducibility, batch correctness, and cancellation.
- **`default_maze.txt`** — editable default map matching `config.DEFAULT_MAZE`.

## Included example outputs

The `examples/` directory contains `figure_15_8_sample.png` (both averaged plots for seed 2026 and 400 runs), `monte_carlo_400_runs.csv` (200 averaged data records), plus screenshots of the live and sensor interfaces. They are reference outputs; pressing the GUI buttons reruns the experiment with your selected settings.

## Verify and benchmark

```bash
python -m unittest -v tests
python -m compileall -q .
python benchmark.py
```

`benchmark.py` actually computes the default **5 × 400 × 40** experiment and prints runtime and curve endpoints. Runtime varies by machine. The experiment uses vectorized run batches, but its Tkinter front end also uses a background thread, so the interface never blocks waiting for all results.

## Helpful equations

Let `f_t[j] = P(X_t=j | e₁:ₜ)` and let `O_e[j] = P(e|X_t=j)`.

- Start: `f₁ = normalize(prior ⊙ O_e₁)`.
- At `t≥2`: `f_t = normalize((f_(t−1) @ T) ⊙ O_eₜ)` for row-vector form; with column vectors, `Tᵀ f_(t−1)`.
- Viterbi recurrence: `δₜ(j) = log O_eₜ(j) + max_i [δ_(t−1)(i) + log T[i,j]]`. The argmax predecessor is stored in `ψₜ(j)` and backtracked for **each** t.
- Error: `err_t = |r̂_t−r_t| + |ĉ_t−c_t|`.
- Path accuracy: `acc_t = (1/t) Σ_{i=1}^t 1[AP[i] == CPₜ[i]]` where `CPₜ` is the best path for the prefix ending at t.
