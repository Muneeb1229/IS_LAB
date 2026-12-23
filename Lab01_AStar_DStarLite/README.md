# Lab 1: Grid path planning with A* and D* Lite

A Tkinter dashboard that plans a path on a 500 × 500 grid with 28% obstacles. The robot moves in 8 directions (cost 1 straight, √2 diagonal) and may not cut the corner of an obstacle.

## Run

```
python A_star.py
```

No packages to install. The full grid has 250,000 cells, so the window takes a while to draw.

- **A\* (Static)** searches the current map.
- **D\* Lite (Dynamic)** plans a path and repairs it when the map changes.
- **New Random Map** makes a new solvable map.
- Click and drag on the grid to draw or erase obstacles.
- Click a row in the Node Metrics table to outline that cell on the grid.

## Files

| File | What it does |
|---|---|
| `A_star.py` | Grid, octile heuristic, A*, D* Lite and the dashboard |
| `results/` | Screenshots and the benchmark plot |
| `Lab01_Report_Muneeb_ur_Rehman_2023-MC-62.pdf` | Lab report |

## Results

| Test | Result |
|---|---|
| A* on the 500 × 500 map, seed 7 | 751 cells, cost 857.70, peak open list 1,386 |
| A* vs D* Lite path cost, 20 random maps | Identical on all 20 |
| Re-plan after blocking a path cell, 60 cases | D* Lite cost matches a fresh A* search in all 60 |

![A* on a 12 × 12 demo map](results/01_astar_demo_12x12.png)
![Benchmark](results/04_benchmark.png)
