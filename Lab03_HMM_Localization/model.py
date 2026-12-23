"""Maze dynamics and the independent four-wall-bit sensor model.

A state is a FREE cell, and e is a 4-bit observation in order [N,E,W,S].
For epsilon=0, impossible readings have exact probability zero.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from config import DEFAULT_MAZE

# The sensor order intentionally differs from the compass-walk order.
DIRECTIONS = ((-1, 0), (0, 1), (0, -1), (1, 0))  # N E W S
BIT_WEIGHTS = np.array((8, 4, 2, 1), dtype=np.uint8)
ALL_OBSERVATIONS = np.array(
    [[(e >> (3 - k)) & 1 for k in range(4)] for e in range(16)],
    dtype=np.uint8,
)


def observation_code(bits):
    """Pack [N,E,W,S] sensor bits to an integer from 0 to 15."""
    arr = np.asarray(bits, dtype=np.uint8)
    return int(arr @ BIT_WEIGHTS)


def bits_string(bits):
    return ''.join(str(int(v)) for v in bits)


@dataclass
class Maze:
    lines: tuple[str, ...] = DEFAULT_MAZE

    def __post_init__(self):
        self.lines = tuple(line.strip() for line in self.lines if line.strip())
        if not self.lines or not self.lines[0]:
            raise ValueError('Maze cannot be empty.')
        if any(len(line) != len(self.lines[0]) for line in self.lines):
            raise ValueError('All maze rows must have the same width.')
        if any(c not in '.#' for line in self.lines for c in line):
            raise ValueError("Maze must contain only '.' (free) and '#' (wall).")
        self.height = len(self.lines)
        self.width = len(self.lines[0])
        self.wall_mask = np.array([[c == '#' for c in line] for line in self.lines], dtype=bool)
        self.coords = np.array(
            [(r, c) for r in range(self.height) for c in range(self.width)
             if not self.wall_mask[r, c]], dtype=np.int16,
        ).reshape(-1, 2)
        self.n = len(self.coords)
        if self.n == 0:
            raise ValueError('Maze has no free cells.')
        self.index = {tuple(rc): idx for idx, rc in enumerate(self.coords)}
        # Outside-of-grid neighbours count as OBSTACLES in the sensor model.
        self.true_bits = np.array([
            [int((r + dr, c + dc) not in self.index) for dr, dc in DIRECTIONS]
            for r, c in self.coords
        ], dtype=np.uint8)
        self.neighbors = [
            np.array([self.index[(r + dr, c + dc)]
                      for dr, dc in DIRECTIONS if (r + dr, c + dc) in self.index],
                     dtype=np.int32)
            for r, c in self.coords
        ]
        if any(len(neighbors) == 0 for neighbors in self.neighbors):
            locations = [tuple(self.coords[i]) for i, ns in enumerate(self.neighbors) if not len(ns)]
            raise ValueError(f'All free cells must have a free neighbour (isolated: {locations}).')
        self.degrees = np.array([len(ns) for ns in self.neighbors], dtype=np.int32)
        self.padded_neighbors = np.zeros((self.n, 4), dtype=np.int32)
        for i, neighbors in enumerate(self.neighbors):
            self.padded_neighbors[i, :len(neighbors)] = neighbors
        self.T = build_transition_matrix(self)
        self.distance_matrix = np.abs(
            self.coords[:, None, :].astype(np.int32) -
            self.coords[None, :, :].astype(np.int32)
        ).sum(axis=2)

    @classmethod
    def from_file(cls, path):
        text = Path(path).read_text(encoding='utf-8')
        return cls(tuple(line.strip() for line in text.splitlines() if line.strip()))

    def cell_index(self, row, col):
        return self.index.get((int(row), int(col)))

    def is_connected(self):
        visited = {0}
        queue = [0]
        for x in queue:
            for y in self.neighbors[x]:
                if int(y) not in visited:
                    visited.add(int(y))
                    queue.append(int(y))
        return len(visited) == self.n


def build_transition_matrix(maze):
    """T[i,j] = 1/degree(i) if j is a legal 4-neighbour; 0 otherwise."""
    T = np.zeros((maze.n, maze.n), dtype=np.float64)
    for i, neighbors in enumerate(maze.neighbors):
        T[i, neighbors] = 1.0 / len(neighbors)
    return T


def build_sensor_vectors(maze, eps):
    """Return 16 x n likelihood array; each row is the board's O_e vector.

    Observations are conditional on a location, so COLUMNS sum to 1.
    A diag(O[e]) matrix need not be stored explicitly: multiplying the
    predicted belief elementwise by O[e] is exactly equivalent.
    """
    eps = float(eps)
    if not 0 <= eps <= 1:
        raise ValueError('Sensor flip probability epsilon must be in [0,1].')
    d = np.count_nonzero(
        ALL_OBSERVATIONS[:, None, :] != maze.true_bits[None, :, :], axis=2
    )
    return (1.0 - eps) ** (4 - d) * eps ** d


def sample_run(maze, n_steps, eps, rng):
    """Sample X1 uniformly, then 39 moves between 40 observations.

    First observation is a scan of the uniformly sampled X1. This makes
    the first-step Viterbi estimate argmax(prior * likelihood).
    """
    if n_steps < 1:
        raise ValueError('Number of observations must be positive.')
    states = np.empty(n_steps, dtype=np.int32)
    obs = np.empty(n_steps, dtype=np.uint8)
    states[0] = rng.integers(maze.n)
    for t in range(n_steps):
        if t:
            ns = maze.neighbors[states[t - 1]]
            states[t] = ns[rng.integers(len(ns))]
        flips = (rng.random(4) < eps).astype(np.uint8)
        obs[t] = observation_code(maze.true_bits[states[t]] ^ flips)
    return states, obs


def sample_runs_batch(maze, n_runs, n_steps, eps, rng):
    """Vectorized equivalent of sample_run for efficient Monte Carlo."""
    states = np.empty((n_runs, n_steps), dtype=np.int32)
    obs = np.empty((n_runs, n_steps), dtype=np.uint8)
    states[:, 0] = rng.integers(maze.n, size=n_runs)
    for t in range(n_steps):
        if t:
            old = states[:, t - 1]
            chosen = (rng.random(n_runs) * maze.degrees[old]).astype(np.int32)
            states[:, t] = maze.padded_neighbors[old, chosen]
        true_bits = maze.true_bits[states[:, t]]
        flips = rng.random((n_runs, 4)) < eps
        obs[:, t] = (np.bitwise_xor(true_bits, flips.astype(np.uint8)) @ BIT_WEIGHTS)
    return states, obs
