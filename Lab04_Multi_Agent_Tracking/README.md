## Latest-step versus whole-path error

The Live Run summary now separates **Latest A/B (%)** from **Path mean A/B (%)**.
Path mean is the arithmetic average of each method's position errors over all
observed steps, using its currently revised path. Each agent is averaged separately.
The step-by-step live table includes Filter, Smooth, and Viterbi.

Equal latest errors are valid: smoothing equals filtering at the newest observation,
where no future observations are available. Viterbi can share their endpoint.
Equal distances can also arise for different estimated cells. Whole-path means
compare more than just the endpoint, but are not guaranteed to differ or to rank
smoothing better than filtering in every run. No artificial differences are introduced.
The inference and error formula are unchanged.

---

## Cardinal movement and percentage error

Actual motion and Viterbi remain restricted to horizontal/vertical neighbor moves
(or staying in place). Filter/smoothing marginal estimates can jump: plots now
break impossible connections and show those estimates as separate points, rather
than drawing diagonal lines or inventing a route. Estimate-to-truth connector
lines are removed. Expected positions are statistical points, not robot motion.

All position-error tables, plots, status text, and CSV exports now use:
**error (%) = 100 × Manhattan position distance / maximum Manhattan distance
between two free cells in the maze**. This is normalized position error, not
the percentage of incorrectly localized time steps. Zero is exact localization.
The normalization is shared by all methods and agents and stays fixed for a maze.

---

## Live path errors and chosen hypotheses (updated)

Run `python main.py`, then **New Run** and **Step** or **Play / Pause**.
**Live Run** now shows Smooth and Viterbi paths by default and a scrollable
step-by-step comparison table below the plots. Each method has one row per
observation: actual and estimated A/B positions, A/B percentage errors, chosen X/Y
hypothesis, **X hypothesis** (True/False), and **Correct?** (True/False).
The small table below the map also shows the latest errors and decisions.

- **X hypothesis=True** means X was selected (reading 1 → A, reading 2 → B).
  **False** means Y (reading 1 → B, reading 2 → A).
- **Correct?** compares the selected hypothesis with the simulated true association.
  Y can display **X hypothesis=False, Correct?=True**. Green/red rows indicate
  correct/incorrect association, independently of position error.
- Evaluation tables reveal truth and correctness even with God view off.
- Rows are revised estimates using observations received so far, not frozen
  earlier decisions. Full smoothing uses only the current prefix; fixed-lag
  smoothing obeys Lag. The newest observation has no future evidence yet.
- The existing single global Viterbi-selected label alignment applies to both
  methods. It uses truth for evaluation, can change between prefixes, and
  does not feed truth into inference. Tied X/Y probabilities remain ambiguous;
  deterministic selection does not imply confidence.
- **Tables** includes both methods' errors, X booleans and correctness.
  **Export CSV** writes the detailed table, a _live_comparison.csv with the
  live table, and the existing _metrics.csv.

---

# System for Tracking Multiple Agents — Data Association Lab

A runnable Python desktop project extending the supplied single-robot HMM lab.
Two agents, anonymous obstacle-sensor pairs, exact joint filtering, forward–backward
smoothing, and a separable log-space Viterbi decoder. **Neither initial position
is given to inference.**

## Run on Windows / VS Code

Extract this folder, open a terminal **inside it**, and use a standard Python
installation (python.org Python includes Tk). Run:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py
```

In VS Code select `.venv\Scripts\python.exe` as the interpreter. This avoids
the previous MSYS2 Python / missing numpy mismatch. Install and launch with
the same interpreter. No ROS, GPU, SciPy, pandas, or network access is needed.

Ubuntu:

```bash
sudo apt install python3-tk python3-venv
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

## First demonstration

1. Leave **u known (debug)** unchecked and H stay probability at 0.5.
2. Choose a scenario; set true noise and assumed noise (motion 0.01–0.30; sensor 0.01–0.50).
3. Click New Run, then Step or Play / Pause. Run to end still animates each step.
4. Select Filter, Smooth, or Viterbi path overlays independently.
5. Inspect Hypothesis, Metrics and Tables. God view reveals true reading sources
   and true hypothesis; it never changes inference. Ground truth path visibility
   is controlled separately for teaching/evaluation.
6. Save PNG exports the selected plot tab. Export CSV writes the hypothesis/path
   table and a companion `_metrics.csv` with per-agent and prefix metrics.
7. Click the maze in Explore sensor mode to open the 16-observation probability table.
   Use the four dropdown menus to choose any free start/goal cells, or Random starts / goals. New Run applies parameter edits;
   changing fields during a run does not silently change its inference model.
8. Monte Carlo uses the chosen run count and computes each observed prefix.
   Cancel job stops a batch between prefixes; completed averages remain available
   in its plot. The Tk interface remains on the main thread.

## Initial uncertainty — the user's clarification

There are 64 grid cells, **42 free cells** in this new map (not the former 42).
For n free cells:

- P(X1 A = a) = P(X1 B = b) = 1/n for every free cell.
- Both agents can occupy the same cell. There is no collision/exclusion constraint.
- P(X1 A=a, X1 B=b, W1=w) = 1/(2 n²), including a=b.
- No start, goal, planned route, actual state, actual W, or source label is passed
  to the default inference function. Truth is used only afterwards for scoring.

The simulator has selected true starts so it can produce a run. This does **not**
mean the system knows those starts. The generator supports any free initial cells, including co-location, while
the GUI uses fixed starts and goals for reproducible route comparisons.
The initial heatmaps display the uniform prior before any scan.
The first observation is at the initial cell (t=1), with no preceding move.

## Mathematical consequences: do not promise impossible identification

Under the default assumptions, the complete posterior is invariant under
(a,b,X) ↔ (b,a,Y). Consequently the two single-slot position marginals coincide,
and P(W X)=P(W Y)=0.5 at every time, including smoothing. Independent marginal
argmax paths may coincide or jump; this is mathematically expected. Identical
marginals do not imply that the **joint** posterior has only one occupied cell.
Viterbi chooses a joint trajectory among equally scored label-swapped solutions;
it is a MAP explanation, not evidence that physical identities were recovered.
The deterministic X/Y argmax at a tie is an arbitrary tie-break. No fabricated
confidence is added to make the hypothesis plots look more decisive.

Uniformly averaging over d legal commanded directions also makes the unknown-u
transition uniform over legal neighbours, independent of assumed motion noise:
(1−εM)/d + (d−1) εM/[d(d−1)] = 1/d. True εM still changes agent trajectories.
STAY_PROB=0.05 adds parking support; it is a deliberate approximate model of
unknown goals, not knowledge of which agent has parked.

Increasing noise need not monotonically worsen every finite experiment.
Smoothing is not guaranteed to improve MAP accuracy on each run. With perfectly
symmetric labels and independent 50/50 associations, **close-start scenarios
cannot be claimed to reduce hypothesis accuracy below an identifiable baseline**;
physical A/B association is unidentifiable in every scenario. Such qualitative
claims are therefore discussed, not enforced as misleading acceptance tests.

## Motion, goals, and debug assumptions

The connected original map is:

```text
....#.....#.....
##..#.##.#.#.###
#...#.##.#...##.
..#...#....#....
```

All movement is a single cardinal step into a free cell. BFS provides the next
command toward the agent's private goal. Command succeeds with 1−εM; each other
free neighbour gets εM/N. At a dead end the only move has probability 1. Agents
replan from the actual cell after every move, and remain parked once at the goal.
Co-location and crossings are allowed. End when both goals are reached or max
observations is reached. A short scenario can legitimately finish before 42.
The GUI locks the original 4×16 map. Endpoints are selectable from dropdown menus or with Random starts / goals.

Debug u-known mode deliberately supplies the **agent-labelled compass commands**
to the corresponding slots. This breaks default anonymity and can break label
symmetry; it is an oracle comparison, not a deployable anonymous tracker. At a
hypothetical cell where the observed compass direction is blocked, command success
bounces in place while its noise is distributed over free neighbours. A parked
command is identity at all hypothetical cells. This completes a defined kernel
without supplying true cells or goals. Debug kernels can differ between agents;
the general factorisation is T_A^T F T_B. Unknown-u uses the same T for both.

## Hypotheses and inference

Sensor bit order is **N,E,W,S**. Borders are obstacles. Four independent flips
produce P(e|x)=(1−εS)^(4−d) εS^d for Hamming distance d. All 16 possible readings
are enumerated and columns sum to one. Both agents always emit exactly one scan;
a single random permutation creates the received pair, so no duplication occurs.

W X: reading 1 from A, reading 2 from B.
W Y: reading 1 from B, reading 2 from A.
H defaults to all 0.5; the symmetric sticky experiment changes diagonal H through
the GUI and uses the same H for generation and inference.

Filtering stores F[w,a,b], mixes W through H, applies T_A^T F T_B, multiplies
outer-product likelihoods, and normalises globally. The first update uses the
uniform prior directly. No n²×n² transition matrix is built in production.
Backward recursion is H-weighted T_A (L_next * beta_next) T_B^T. Full smoothing
uses a single backward pass; fixed-lag estimates at k use observations through
min(k+L,t). At the newest sample smoothing equals filtering. It includes the
same forward filter, and revises previous estimates whenever new scans arrive.

Viterbi uses log probabilities and two max-plus contractions over previous
positions, then stores hypothesis and position backpointers. Complexity is
O(t n³), memory O(t n²), with no Kronecker matrix. Every animation step decodes
only e1…et: using a complete future path and truncating it would leak evidence.
Viterbi steps respect the inference motion support (stay or cardinal neighbour).
Marginal estimators may jump; jump counts are displayed for all three methods.

## Scoring and label alignment

- Error is Manhattan distance per agent, plus their mean.
- Path accuracy at prefix t is the fraction of correct cells along 1…t.
- Hypothesis accuracy is the fraction of correct W labels along 1…t.
- Exactly one direct/swapped permutation is chosen by total Viterbi cell hits
  across the whole available prefix, then applied to **all three methods** and W
  (swapping slots complements W). A tie selects direct. This alignment is an
  evaluation-only oracle, never an inference input. At end of run there is one
  fixed permutation for all time steps, never a new permutation per row.
- During animation the best whole-prefix permutation can change as evidence
  grows; this is shown explicitly. Prefix curves preserve the score computed at
  that prefix. Revised curves show past estimates under the current evidence.
- Expected-position mode takes the posterior coordinate mean, possibly in a wall
  or between cells. Its exact-cell accuracy is therefore usually low; fractional
  Manhattan errors and jump counts are descriptive, not physical trajectories.
- P(X) in the comparison table is label-aligned; live heatmaps and live posterior
  readout are raw slot probabilities. CSV true-W and match fields remain hidden
  unless God view is enabled. Position truth remains available for lab evaluation.

## Whiteboard → modules

| Concept | Implementation |
|---|---|
| 4×16 map, free states | `config.py`, `model.Maze`, `validate_maze` |
| Private BFS paths, noisy commands, εM | `shortest_path`, `motion_row`, `generate_run` |
| Unknown commands, parking support | `system_transition` |
| N,E,W,S bits, εS, 16 likelihoods | retained `Maze.true_bits`, `build_sensor_vectors` |
| Anonymous scan pair; W X/W Y | `generate_run`, `inference.likelihood` |
| Uniform joint initial uncertainty | `inference.prior` |
| Joint HMM filtering | `forward_filter_step` |
| Full / fixed-lag smoothing | `backward_step`, `smooth_full`, `smooth` |
| Connected maximum-probability paths | `viterbi_prefix` |
| One global label permutation, accuracy | `alignment`, `metrics`, `experiments.analyse` |
| Animation, hypotheses, per-position table | `gui.py` |
| Cancellable averaging over prefixes | `experiments.monte_carlo` |

The original maze representation, 4-bit sensor likelihood, NumPy/Tkinter/
Matplotlib approach and module structure were reused. The old single-agent
inference and GUI were replaced to support the joint hidden state.

## Validation

```bash
python -m unittest -v tests
python demo.py
```

Tests cover independent uniform starts including co-location, stochastic rows,
normalised 16-reading sensor likelihoods, empirical noisy-motion frequencies,
dead ends, legal true motion, one reading per agent, association balance,
normalised posteriors, symmetry, smoothing endpoint and fixed-lag zero,
**dense tiny-model oracle comparisons for filtering, smoothing and Viterbi**,
t=1 Viterbi, finite low-noise scores, connected decoded paths, debug mode,
label permutation, and prefix runtime. `demo.py` saves a scientific preview,
full hypothesis/path table and numeric validation summary without a display.
The package was checked in a headless environment; an actual Tk window could
not be opened here because no display server is installed. All plot/tab drawing
routines were exercised with the Agg canvas; desktop interaction still needs a
local check. UI controls use Tk standard widgets and matplotlib TkAgg.

## Scope and optional controls

Step Back is omitted (optional in the brief). Inference and batch computations
run in a background worker; plot drawing and table population run in Tk.
Maximum steps is an entry (1–500); animation delay is an entry in milliseconds.
Sensor and motion noise have both sliders and entries. Hypothesis/sensor panels
are tabs rather than extra visibility checkboxes. The batch tab plots averages;
its per-step counts exclude runs that already reached both goals. Batch PNG
export is supported; the main CSV export covers the live run, not the batch.

## Display correction (20 October 2026)

The Hypothesis tab now displays the initial 50/50 prior before observations,
with visible markers at the first observation and an explanation of coincident
probability curves. Live-run Manhattan errors are in a separate summary table;
legend and map each have their own panel. The sensor cell description has a
dedicated row and the 16-reading table is bounded within its own panel.
Headless layout regressions cover small and large figure sizes. Run all checks
with `python -m unittest discover -p "test*.py" -v` (11 tests).

## Fixed original map and routes

Restored `default_maze.txt` exactly from the uploaded previous HMM project:
4 rows × 16 columns, 42 free cells. The map remains fixed. The latest update restores endpoint selection through
four dropdowns and a Random starts / goals button; map loading remains hidden. Each of the three scenarios has fixed
endpoints and deterministic BFS planned paths, shown as faint dotted lines
before animation begins. Reset and New Run preserve that selection. Only
explicitly choosing another scenario changes the planned routes. A run with
the same seed, noise and endpoints reproduces the same true paths. Actual
paths can deviate under motion noise; estimated paths can revise with inference.
The original uploaded project had one random-walk robot, so it contained no
predefined pair of A/B paths to copy. These two-agent routes use its exact map.
Initial inference remains uniform: 1/42 for each slot and 1/3528 for each
(a,b,W), regardless of the fixed simulated starts.

## Endpoint menus and sensor noise up to 0.50

Start A, Goal A, Start B and Goal B each have a dropdown containing only the
42 free cells, listed as zero-based (row, column). Selecting a cell resets the
active run and shows the new planned routes; press New Run and Play to animate.
Random starts / goals independently samples all four cells with replacement,
so shared starts, shared goals and start=goal are valid. The random selection
is synchronised to all four menus and stays selected across Reset/New Run.
Preset buttons also synchronise the menus. Original map geometry is unchanged.

True and assumed sensor noise now accept 0.01–0.50; the sensor slider reaches
0.50. Motion noise remains 0.01–0.30. At sensor noise exactly 0.50 all 16
readings have probability 1/16 at every cell: observations carry no location
information. The inference prior remains uniform even for manually chosen starts.

## Randomised case buttons

Close, Overlapping and Non-overlapping now sample new endpoints on every click,
including when the same button is pressed again. The previous endpoint tuple
is excluded to avoid an immediate repeat. All four dropdowns update together.
The map remains the original fixed maze; Reset/New Run replays the selected
endpoints until another case, manual dropdown or Random button is selected.

Constraints apply to the deterministic planned BFS routes:
- Each agent has at least two planned moves. Starts differ and goals differ.
- Close: the two starts are at most two legal moves apart, and the two goals
  are also at most two legal moves apart.
- Overlapping: the two routes share at least two free cells.
- Non-overlapping: route cell sets are disjoint.

Motion noise can still create deviations or crossings. The unrestricted Random
starts / goals button continues to sample without these case constraints.
Case selection uses fresh randomness; the seed field controls execution after
selection. Selected endpoints are visible in the menus and can be recorded for
reproduction. Fixed `SCENARIOS` coordinates remain only as reproducible fixtures
for headless examples and tests; the GUI no longer uses them as case presets.
