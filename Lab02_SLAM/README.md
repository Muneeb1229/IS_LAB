# Lab 2: SLAM with variable field of view

A robot in an unknown 10 × 10 grid world (25 to 30% obstacles) estimates its pose and builds its map at the same time. It sees only a noisy 3 × 3 area around itself, and its motion sometimes goes wrong.

At each step the program scores 15 pose hypotheses (5 moves × 3 rotations) by comparing the real perception with the perception predicted from the estimated map. The best pose is then used to update a log-odds map.

## Run

```
python slam.py          # window size fits your screen
python slam.py 1.6      # set the window scale yourself
```

No packages to install.

## Files

| File | What it does |
|---|---|
| `slam.py` | World, motion and sensor models, localization, map update, Auto Explore and the GUI |
| `correction_test.py` | Repeats the correction-range test 200 times and counts corrections (needs the same folder as `slam.py`) |
| `results/` | Screenshots with seed 42 and the output of `correction_test.py` |
| `Lab02_Report_Muneeb_ur_Rehman_2023-MC-62.pdf` | Lab report |

## Results (seed 42, 28 obstacles)

| Screenshot | What it shows |
|---|---|
| `01_motion_error.png` | Matching table and estimated pose after a random motion error |
| `02_move_and_rotate.png` | Right + 15° clockwise gets 90% in the matching table; the estimated position is 1 cell off |
| `03_auto_explore.png` | Auto Explore, pose error 0.10, sensor noise 0.03: 180 steps, 96 of 100 cells mapped, 55% map accuracy, 8 of 43 motion errors corrected |
| `04_injected_1_cell.png` | Accurate map, 1-cell error injected: corrected to 0.00 cells after one Stay step |
| `05_injected_2_cells.png` | Same map, 2-cell error injected: stays at 2.00 cells |

`python correction_test.py` repeats the correction-range test 200 times:

| Injected error | Accurate map (motion errors off while mapping) | Map built with motion errors 0.10 |
|---|---|---|
| 1 cell | corrected in 165 of 200 runs | corrected in 33 of 200 runs |
| 15° | 0 of 200 | 2 of 200 |
| 2 cells | 0 of 200 | 0 of 200 |

An error can be corrected only if the true pose is among the 15 hypotheses and the map is accurate. The 15° error stays because, from a 0° heading, the 3 × 3 view covers the same cells after a 15° turn.

![1-cell error corrected](results/04_injected_1_cell.png)
