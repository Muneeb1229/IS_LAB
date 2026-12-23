## Live PF/KF graphs

The **PF vs KF graphs** tab updates at every step. Blue = PF; orange = KF. The upper plot shows cumulative mean normalized position error across all agents; the lower plot shows cumulative exact-cell accuracy with a dashed 90% target. These are separate metrics, not complements. New / Reset clears the curves.

# Lab 5 — Tracking N agents with Particle and Kalman Filters

A continuation of the two-agent data-association lab, using the two methods
written on the Lab 5 board. This is a standalone Python desktop application.
It does not require the earlier Lab 4 files.

## Start here

Python 3.10 or newer is recommended. Open a terminal in this folder:

```sh
python -m pip install -r requirements.txt
python main.py
```

On Windows, after installing the requirements, you can double-click
`run_windows.bat`. On Ubuntu, install Tk if needed:

```sh
sudo apt install python3-tk
python3 -m pip install -r requirements.txt
python3 main.py
```

Use **New / Reset → Play / Pause**. **Step** advances one observation.
Settings take effect when you press New / Reset. Export CSV saves all completed
steps, not just the current table, with a companion JSON file containing the
settings, map and summary.

## Large live run and step-by-step data

Press **Play / Pause** to open a separate, maximized animation window.
**Open live window** opens it without starting playback. **F11** toggles
fullscreen; **Esc** exits fullscreen. The map fills the window instead of
sharing its height with the data tables. Closing the live window pauses playback;
you can reopen it without losing the run.

The original window contains settings and two tabs:

- **Live data association:** choose a completed step or enable **Follow latest
  step**. For each agent and each method, inspect the chosen reading, its noisy
  coordinates, the simulated true source, True/False association correctness,
  actual/estimated positions, percentage error and nominal command.
- **Hypotheses • every step:** the full PF and KF reading-to-agent assignments,
  whole-hypothesis True/False correctness, number of correct assignments, and
  the true assignment. Double-click a row to inspect its step in the live-data
  tab. Horizontal and vertical scrollbars keep large-N results accessible.

For N agents, the hypothesis is a permutation of readings rather than X/Y.
**r3 → A2** means “assign reading 3 to agent 2.” Whole-hypothesis correctness
is True only if every agent's assignment is correct. Individual assignments
have their own True/False values. Green/red shading refers to association
correctness, not position accuracy.

Both **sensor-noise** and **motion-noise sliders** are shown in the settings
window, alongside editable numeric values. Changes apply when you press
**New / Reset**, not midway through an existing run. The status line shows the
active noise values, which may differ from edited values until you reset.

In the animation window, use **Data / hypotheses** to bring the tables forward.
The same Play/Pause and Step controls are available in both windows.
Use **Show** to display PF, KF, both, or actual positions only; switch off
**Paths** to reduce clutter.

- Solid paths and dots: actual positions. Dashed paths and ×: PF.
  Dotted paths and +: KF. The star is the planned route intersection.
- The map shows at most 80 recent steps. Evaluation, step inspection and CSV
  export retain all completed steps.
- Agent colours repeat after 20 agents. Numbers label current positions for
  runs of at most 30 agents; table rows identify every agent.
- Export CSV creates the detailed all-step data CSV, an additional
  **_hypotheses.csv** file, and a JSON settings/summary file.

## Controls and supported range

| Control | Meaning | Default | Accepted range |
|---|---|---:|---:|
| Agents | Number of tracked agents | 6 | 2–100, subject to map capacity |
| Grid side | Square grid width and height | 20 | 10–64 |
| Obstacles % | Fraction of all grid cells blocked | 28 | 25–30 |
| Sensor σ | Gaussian noise standard deviation per coordinate, in cells | 0.20 | 0.01–3 |
| Motion noise | Probability of replacing a commanded move with a random legal action | 0.10 | 0–0.80 |
| Particles / agent | PF samples for each track | 2,000 | 100–200,000 |
| Steps | Number of observed movement steps | 100 | 1–2,000 |
| Seed | Reproducible map, motion, measurements and PF randomness | 7 | Nonnegative integer |

There is a four-million-particle total limit to avoid accidental memory exhaustion.
Six agents × 100,000 particles = 600,000 particles. More particles cost time and
do not necessarily improve data association. Small grids may reject large agent
counts. Integer obstacle counts are rounded and clamped so actual coverage always
remains between 25% and 30%; the map title shows the actual percentage.

## Model assumptions — important for the lab presentation

1. **One labelled start calibration.** Both trackers receive the same known
   initial positions. This establishes agent identities. That calibration is
   excluded from accuracy scores. This is tracking from known initial identities,
   not globally localizing unknown identities from a uniform prior.
2. **Known nominal commands.** A traffic controller plans legal cardinal moves
   and broadcasts one command per agent. Both filters receive those commands.
   Motion noise is applied *after* commands are issued, and the resulting actual
   move is not supplied to either filter. The controller uses true simulator
   positions for planning; this is a controlled-robot experiment, not tracking
   uncooperative targets with unknown controls.
3. **Anonymous position sensor.** Each step produces exactly N noisy (row, column)
   readings, shuffled into random order. Noise is independent Gaussian noise
   with the selected σ. No dropped detections, false alarms, identity tags, or
   sensor-provided associations are assumed. Measurements can lie outside the
   maze; the raw Gaussian readings are not silently clipped.
4. **Changed sensor from Lab 4.** The old four-bit wall sensor is not retained.
   A direct position observation gives a linear measurement model for the KF.
   A standard linear KF would not directly model the old wall-bit likelihood.
5. **Shared routes and collision avoidance.** Every planned route passes through
   the central hub, then to a destination and back. Agents move up/down/left/right
   or wait. Reserved cells prevent simultaneous occupancy and head-on edge swaps.
   Priority rotates each step. Congestion can cause waiting or deadlock until
   random motion clears it; this is not an optimal multi-agent path planner.
   Planned paths always intersect; finite runs may not bring every agent to the
   hub. Benchmarks report actual shared visited cells and hub visitors as well.
6. **Truth is for evaluation after inference.** Tracker update functions receive
   anonymous measurements and nominal controls, never true current positions,
   true reading sources, destination cells or full future paths. Both trackers
   know the map. Identity is fixed from calibration; no post-hoc label swapping
   is used to inflate scores.

These assumptions are intentionally stated rather than hidden behind a high
accuracy number. Changing them changes the difficulty and the result.

## Particle Filter

There is one weighted grid-state particle set per agent. For each step:

1. Propagate particles using the known command. Commands into walls or outside
   the grid leave a particle in place. A random-cardinal/stay component with
   probability `min(0.95, motion_noise + 0.15)` maintains support for motion noise
   and unobserved collision stops. The extra 0.15 is a declared robustness margin,
   not an inferred physical parameter.
2. Build predicted weighted cell histograms. Evaluate each anonymous reading's
   Gaussian position likelihood over grid cells.
3. For track i and reading j, the association score is the integral of that
   likelihood against track i's predicted particle distribution. A one-to-one
   minimum-cost assignment selects a single association hypothesis.
4. Weight particles with the selected reading's likelihood, normalizing in log
   space for stability. Report the most probable free cell.
5. Resample systematically only if effective sample size is below half the
   particle count.

This is a factorized bootstrap PF coupled by hard data association, **not** an
exact joint N-agent posterior or an exhaustive multiple-hypothesis tracker.

## Kalman Filter — linear model

State is the continuous 2D position `[row, column]`:

```text
x[t] = I x[t-1] + I u[t] + w[t]
z[t] = I x[t] + v[t]
R = sensor_sigma² I
Q = (0.20 + motion_noise) I
```

The KF predicts using the same published command as the PF. Each reading is
scored by Gaussian innovation likelihood, then a one-to-one assignment is
selected. The measurement update uses a Joseph-form covariance update to preserve
positive semidefiniteness. Q is a heuristic covariance for noisy moves and waits.

The internal KF estimate remains continuous. Only its reported cell is projected
to the nearest free cell for a fair grid-cell accuracy comparison. This projection
is a map-aware output operation, not part of the linear Kalman equations.
Obstacles, discrete random actions and hard associations make the overall
simulation non-Gaussian; the KF is therefore an approximate baseline here.

### Association constraint shared by both methods

Both start with Hungarian assignment. If a selected association implies two
adjacent tracks have exchanged cells head-on, compare the two single-edge
exclusions and keep the cheaper reassignment. Repeat up to 2N times. This is a
bounded greedy no-swap repair based on the previous estimated cells; it is not
an exact combinatorial optimizer and can be wrong after earlier tracking errors.
It only uses tracker estimates and observations, not true source labels.

Neither tracker is forced to output a physically continuous path. Marginal
estimates can jump or be wrong. The display breaks impossible connections rather
than inventing intermediate moves or drawing diagonal motion.

## Metrics: do not confuse accuracy with normalized error

**Path accuracy (%)** = 100 × exact grid-cell matches / all observed agent-steps.
An estimate must match the correct agent's true cell. The initial calibration
is excluded. **PASS** means this observed percentage is at least 90%; it is not
a statistical guarantee of future performance.

**Latest position error (%)**, shown in each live table row:

```text
100 × (|estimated_row − true_row| + |estimated_col − true_col|) / D
```

D is the maximum Manhattan distance between any two free cells in that map.
It is a fixed normalization, not an obstacle-aware shortest-path distance.
**Mean error (%)** averages this error over all completed agent-steps. It is
not `100 − path accuracy`, and a larger map can make normalized error look small
even when exact-cell accuracy is poor. The 90% target uses exact-cell accuracy.

**Association accuracy (%)** counts whether each reading was assigned to its
actual simulated source agent. Low sensor noise can still produce identity swaps.
Waiting steps count toward path accuracy, so benchmarks also report accuracy
on moving steps and the percentage of agent-steps with real movement.

## Run tests and benchmarks

```sh
python -m unittest -v tests test_gui
python benchmark.py --steps 100 --seeds 0 1 2
python benchmark.py --sweep --steps 100 --seeds 0 1 2
python benchmark.py --agents 20 --size 40 --particles 100000 --steps 100
```

The sweep changes one variable at a time: grid size, N, sensor noise, motion
noise and particles. Results are checkpointed after each configuration.
`benchmark.csv` includes per-seed accuracy, error, association correctness,
moving-step accuracy, movement fraction, shared cells, hub visitors and filter
runtime. `summary.json` contains grouped means, worst seed and whether **every
tested seed** reached 90%.

Read `RESULTS.md` for the included measured results. A largest passing tested
value is not a universal maximum. Separate maxima cannot be combined into a
single guaranteed setting, and performance need not change monotonically with
noise or grid size. More seeds and different maps are needed for a strong claim.

## Efficiency and files

The original exact two-agent HMM does not scale to N agents. This lab uses
factorized distributions and an N×N assignment matrix, avoiding factorial
hypothesis enumeration. PF propagation is vectorized over particles; cell
histograms reuse likelihood calculations. Nearest-free-cell queries use a KD
tree. Pairwise swap detection is vectorized. GUI simulation work runs on one
background worker; Tk widgets are only updated on the main thread.

| File | Purpose |
|---|---|
| `main.py`, `run_windows.bat` | Start the desktop application |
| `core.py` | Map, simulation, both filters, association and scoring |
| `gui.py` | Large live window and step-by-step data tables |
| `benchmark.py` | Headless experiments and parameter sweeps |
| `tests.py` | Model, numerical, association, export and plot regressions |
| `RESULTS.md` | Tested results and limitations |
| `results/`, `results_sweep/` | Saved benchmark CSV and JSON files |

The supported limits are software guardrails, not claims about your laptop's
speed. Large N increases assignment work; hundreds of thousands of particles
per agent increase memory and PF runtime. Start with 2,000 particles per agent.
