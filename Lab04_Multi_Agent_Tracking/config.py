"""All default settings; sensor bit order is N,E,W,S."""
DEFAULT_MAZE = ('....#.....#.....', '##..#.##.#.#.###', '#...#.##.#...##.', '..#...#....#....')
ROWS, COLS = 4, 16
EPS_MIN, EPS_MAX = .01, .30
SENSOR_EPS_MAX = .50
EPS_M, EPS_S = .10, .10
MAX_STEPS, SEED, STAY_PROB = 42, 7, .05
H = ((.5,.5),(.5,.5))
MC_RUNS, SPEED_MS = 10, 300
SCENARIOS = {
 'Non-overlapping': ((0,0),(0,3),(3,12),(3,15)),
 'Overlapping': ((0,0),(0,15),(0,15),(0,0)),
 'Close': ((0,1),(1,3),(0,2),(2,3)),
}

# Random scenario constraints, measured on planned BFS routes before motion noise.
SCENARIO_MIN_MOVES = 2
CLOSE_MAX_MOVES = 2
OVERLAP_MIN_CELLS = 2
