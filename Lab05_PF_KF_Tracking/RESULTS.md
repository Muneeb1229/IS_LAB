# Measured Lab 5 results

Benchmark date: 28 October 2026. These are measured results from this execution environment, not predicted performance on a particular laptop.

63 configuration/seed runs; two filters evaluated in each run. Each run contains 100 movement/observation steps. Seeds are 0, 1, 2. Default parameters: 20×20 grid, six agents, 28% obstacles, sensor σ = 0.20 cells, motion noise = 0.10, 2,000 particles per agent.

All methods receive the same initial calibration, known nominal commands and anonymous readings. Read README.md for the controlled-motion and collision-avoidance assumptions.

## Baseline

| Method | Mean exact-cell accuracy | Worst seed | Mean computation / step | All seeds ≥90%? |
|---|---:|---:|---:|---|
| PF | 99.50% | 99.33% | 1.20 ms | Yes |
| KF | 96.56% | 93.83% | 0.20 ms | Yes |

Initial calibration is excluded from scores. Baseline movement fractions were 16.8–51.2%: waiting can be common because routes share narrow corridors. Baseline moving-step accuracy was at least 99.25% for PF and 95.05% for KF, so the baseline result is not solely due to stationary samples. Baseline runs shared 18–30 actually visited cells among agents, although not every agent reached the central hub within 100 steps.

## Largest passing values in the tested set

Each row changes only its named parameter from the baseline. Both the mean and every individual seed must meet 90% for a value to qualify. These are finite-sample observations, not universal or simultaneously achievable maxima.

| Parameter varied | PF largest tested passing value | KF largest tested passing value |
|---|---:|---:|
| Square grid side | 64 | 64 |
| Number of agents | 100 | 6 |
| Sensor σ (cells) | 0.2 | 0.2 |
| Motion noise probability | 0.3 | 0.1 |
| Particles per agent | 100000 | 100000 |

Non-monotonic examples: KF passed 64×64 but failed one or more seeds at 32×32 and 48×48. PF passed motion noise 0.30 but failed a seed at 0.20. These changes reflect different trajectories, map layouts and hard-association failures; do not interpolate a guaranteed threshold. At sensor σ = 0.30, neither method passed all three seeds. More particles do not resolve fundamentally ambiguous associations.

## Every tested configuration

| Variable | Value | PF mean / worst (%) | KF mean / worst (%) | Both pass all seeds? |
|---|---|---:|---:|---|
| baseline | defaults | 99.50 / 99.33 | 96.56 / 93.83 | Yes |
| size | 12 | 99.61 / 99.50 | 99.06 / 98.83 | Yes |
| size | 32 | 99.61 / 99.50 | 93.67 / 83.17 | No |
| size | 48 | 98.06 / 95.00 | 78.61 / 43.67 | No |
| size | 64 | 99.83 / 99.67 | 99.00 / 98.83 | Yes |
| agents | 2 | 99.50 / 99.00 | 99.50 / 99.00 | Yes |
| agents | 12 | 99.58 / 99.42 | 79.64 / 69.33 | No |
| agents | 24 | 96.93 / 91.62 | 79.85 / 72.42 | No |
| agents | 48 | 98.22 / 95.46 | 83.07 / 80.40 | No |
| sensor | 0.1 | 100.00 / 100.00 | 90.56 / 74.67 | No |
| sensor | 0.3 | 84.50 / 75.50 | 56.11 / 44.83 | No |
| sensor | 0.5 | 52.28 / 47.00 | 45.00 / 31.83 | No |
| sensor | 0.8 | 52.67 / 43.33 | 33.39 / 17.50 | No |
| motion | 0.0 | 99.61 / 99.50 | 99.44 / 99.17 | Yes |
| motion | 0.2 | 95.83 / 88.67 | 91.61 / 87.67 | No |
| motion | 0.3 | 99.00 / 98.50 | 80.00 / 70.83 | No |
| motion | 0.5 | 95.22 / 86.50 | 74.89 / 40.83 | No |
| particles | 500 | 99.56 / 99.33 | 96.56 / 93.83 | Yes |
| particles | 20000 | 99.50 / 99.33 | 96.56 / 93.83 | Yes |
| particles | 100000 | 99.50 / 99.33 | 96.56 / 93.83 | Yes |
| agents | 100 | 95.49 / 92.67 | 81.30 / 72.21 | No |

## Runtime and validation

Runtime excludes GUI rendering, map setup and file export. The high-particle experiment uses 100,000 particles per agent (600,000 total for six agents). Plot rendering can dominate the small baseline computation cost. Large-agent cases often include congestion; consult movement_pct and moving_accuracy_pct in the CSV rather than relying only on overall accuracy.

Automated tests cover connected obstacle density, legal cardinal routes, common route intersection, collision and edge-swap prevention, truth-stream independence from particle count, hidden realized motion, particle normalization, positive KF covariance, assignment permutations and no-swap repair, metric calculations, CSV shape, and headless plotting in every view mode. Desktop button interaction was not exercised in a graphical session in this environment.

Raw data: examples/benchmark/benchmark.csv; grouped data: examples/benchmark/summary.json; per-step baseline example: examples/benchmark/example_live_data.csv.

## Interface update

The separate large live window, per-step tables and noise sliders do not change the inference model. The original 63 benchmark runs remain applicable. The expanded 18-test suite also verifies hypothesis values, history insertion, step inspection, play/pause scheduling and live-window closure using headless widget mocks. Native Windows window sizing and interaction still require a desktop run.
