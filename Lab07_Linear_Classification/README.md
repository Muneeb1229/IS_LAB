# Linear Classification for Quadcopter Flight-Mode Recognition

STRAIGHT (0) vs GENTLE TURN (1) with binary logistic regression written from scratch in NumPy.

## Files
| File | What it does |
|---|---|
| `quad_sim.py` | Kinematic simulator: 50 flights, 30-45 s, 4-7 random STRAIGHT/TURN segments (3-8 s), smooth 0.5-1.0 s ramps, phi = atan(vh*omega/g), theta = atan2(vz, vh), p/q/r by central differences, ±0.5 s transition samples excluded, optional Gaussian noise. |
| `logreg.py` | Standard scaler (train-only stats), logistic regression (mini-batch GD or Adam, L2, early stopping on val loss, restore best weights), stable BCE, confusion matrix, precision/recall/F1, ROC and AUC. |
| `run_lab.py` | Full pipeline: generate, check, split 35/7/8 by flight, train, evaluate on test once, Figures 1-7, results table, learning-curve experiment, extensions. |

## Live simulation window
```bash
python quad_sim.py                 # animates flight 0 (same flights as the dataset)
python quad_sim.py --flight 19     # pick any flight 0-49
python quad_sim.py --speed 8       # faster playback
python quad_sim.py --save flight.gif   # save a GIF instead of opening a window
```
Left: 3D path coloured by mode (blue dashed = STRAIGHT, red = GENTLE TURN) with the quadcopter and its heading.
Right: roll phi and yaw rate r over time, mode shaded. Close the window to exit.

## Run the lab
```bash
pip install -r requirements.txt
python run_lab.py              # full lab, about 15 s on a laptop
python run_lab.py --noise 1.0  # with measurement noise on the main dataset
python run_lab.py --quick      # fast demo (no extensions)
```
Everything is written to `outputs/`.

## Settings
- Seeds: simulator 42, split 2024, model init/shuffle 7
- dt = 0.1 s, speed 2-5 m/s for both classes, straight |omega| <= 0.02 rad/s, turn |omega| = 0.05-0.20 rad/s with random sign, vz ~ N(0, 0.03) for both classes, altitude 2-8 m
- Model: 12 standardized inputs, 1 logit, BCE + L2 (1e-4), SGD lr 0.01, batch 64, max 200 epochs, patience 15, threshold 0.5

## Outputs
| Output | Manual item |
|---|---|
| `fig1_trajectories.png` | Figure 1, x-y paths and z vs time |
| `fig2_class_distribution.png` | Figure 2, counts and % per split |
| `fig3_learning_curves.png` | Figure 3, BCE and accuracy vs epoch, best epoch marked |
| `fig4_confusion_test.png` | Figure 4, test confusion matrix |
| `fig5_roc.png` | Figure 5, ROC and AUC |
| `fig6_feature_distributions.png` | Figure 6, phi/r/vz/theta histograms, phi-r scatter with boundary, learned weights |
| `fig7_learning_curve_flights.png` | Section 5, test accuracy/AUC vs 7-35 training flights (mean ± std over 5 draws) |
| `ext1_noise_sweep.png`, `ext6_*.png`, `ext5_feature_subsets.csv` | Section 7 extensions 1, 3, 5, 6 |
| `results_table.csv` | Section 4.1 results table |
| `flight_split.csv` | Flight IDs per split (disjointness evidence) |
| `dataset.csv`, `trajectories_full.csv` | Model dataset and full chronological trajectories |
| `training_history.csv`, `scaler_and_weights.csv`, `results_summary.json`, `run_log.txt` | Logs and numbers |
