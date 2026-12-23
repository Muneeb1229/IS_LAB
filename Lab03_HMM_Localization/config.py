"""One place for the experiment, color, and default-maze constants."""

N_RUNS = 400
N_STEPS = 40
EPS_VALUES = (0.00, 0.02, 0.05, 0.10, 0.20)
DEFAULT_EPS = 0.02
DEFAULT_SEED = 2026
MAX_STEPS = 250
MAX_RUNS = 10000

# Reconstructed from the photographed 4 x 16 maze (42 traversable states).
# Two swaps in wall/free placement make the maze connected and remove an
# isolated cell, which would otherwise violate the always-move requirement.
# Coordinates are (row, column), zero indexed.
DEFAULT_MAZE = (
    '....#.....#.....',
    '##..#.##.#.#.###',
    '#...#.##.#...##.',
    '..#...#....#....',
)

BG = '#0b1220'
PANEL = '#111e31'
PANEL_ALT = '#192b42'
TEXT = '#ecf4ff'
MUTED = '#9eb0c8'
ACCENT = '#48d3bb'
BLUE = '#45a3ff'
RED = '#ff7584'
YELLOW = '#ffcf75'
PLOT_BG = '#101b2b'
EPS_STYLES = ('-', '--', ':', '-.', (0, (6, 2, 1, 2)))
EPS_COLORS = ('#5bd6d0', '#70a7ff', '#edb66c', '#b897ff', '#ff7986')
