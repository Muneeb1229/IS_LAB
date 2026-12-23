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


# Two-agent extension. The original Maze and 4-bit sensor implementation are retained.
from collections import deque
from config import STAY_PROB, H

def shortest_path(maze, start, goal):
    parent = {start: None}
    q = deque([start])
    while q:
        x = q.popleft()
        if x == goal:
            path = []
            while x is not None:
                path.append(x)
                x = parent[x]
            return path[::-1]
        for y in maze.neighbors[x]:
            y = int(y)
            if y not in parent:
                parent[y] = x
                q.append(y)
    raise ValueError('Start and goal are disconnected.')

def motion_row(maze, x, command, eps):
    """command is a compass displacement, None means parked.

    In debug mode a command blocked at a hypothetical cell bounces in place.
    This defines a complete transition kernel without revealing the true cell.
    """
    p = np.zeros(maze.n)
    if command is None:
        p[x] = 1
        return p
    target = maze.index.get(tuple(maze.coords[x] + command))
    ns = list(maze.neighbors[x])
    others = [y for y in ns if y != target]
    intended = x if target is None else target
    if not others:
        p[intended] = 1
    else:
        p[intended] += 1-eps
        p[others] += eps/len(others)
    return p

def system_transition(maze, eps, command='unknown', stay=STAY_PROB):
    T = np.zeros((maze.n, maze.n))
    for x in range(maze.n):
        if isinstance(command, str):
            # Uniform command marginalisation cancels eps exactly. Keep the
            # explicit mixture to show how the noisy conditional model enters.
            for y in maze.neighbors[x]:
                T[x] += motion_row(maze,x,maze.coords[y]-maze.coords[x],eps)/len(maze.neighbors[x])
            T[x] *= 1-stay
            T[x,x] += stay
        else:
            T[x] = motion_row(maze,x,command,eps)
    return T

def validate_maze(maze):
    if (maze.height,maze.width) != (4,16) or not maze.is_connected():
        raise ValueError('Use a connected 4 x 16 maze.')
    return maze

def generate_run(maze, starts, goals, steps=42, eps_m=.1, eps_s=.1, seed=7, Hgen=None):
    rng = np.random.default_rng(seed)
    O = build_sensor_vectors(maze,eps_s)
    state = list(starts)
    records = []
    w = int(rng.integers(2))
    for t in range(steps):
        commands = []
        # First reading is at the initial state; transitions follow readings.
        if t:
            for j in range(2):
                path = shortest_path(maze,state[j],goals[j])
                command = None if len(path)==1 else maze.coords[path[1]]-maze.coords[state[j]]
                commands.append(command)
                state[j] = int(rng.choice(maze.n,p=motion_row(maze,state[j],command,eps_m)))
        if t:
            w = int(rng.integers(2)) if Hgen is None else int(rng.choice(2,p=np.asarray(Hgen)[w]))
        readings = [int(rng.choice(16,p=O[:,x])) for x in state]
        records.append(dict(state=tuple(state), obs=tuple(readings if w==0 else readings[::-1]),
                            w=w, commands=commands, sources=('A','B') if w==0 else ('B','A')))
        if state == list(goals):
            break
    return records

def random_case(maze, name, rng=None, previous=None):
    """Sample endpoints conditioned on the requested planned-path relationship.

    Cache deterministic BFS routes, then randomly order route A candidates and
    choose a valid route B. This avoids unbounded rejection sampling. Truth
    noise can later change the relationship, as in the whiteboard experiment.
    """
    from config import SCENARIO_MIN_MOVES,CLOSE_MAX_MOVES,OVERLAP_MIN_CELLS
    rng=np.random.default_rng() if rng is None else rng
    if name not in ('Close','Overlapping','Non-overlapping'):
        raise ValueError('Unknown scenario: '+name)
    if not hasattr(maze,'_case_routes'):
        routes=[];dist=np.zeros((maze.n,maze.n),dtype=int)
        for start in range(maze.n):
            for goal in range(maze.n):
                path=shortest_path(maze,start,goal);dist[start,goal]=len(path)-1
                if len(path)-1>=SCENARIO_MIN_MOVES:
                    routes.append((start,goal,frozenset(path)))
        maze._case_routes=routes,dist
    routes,dist=maze._case_routes
    for ai in rng.permutation(len(routes)):
        sa,ga,pa=routes[ai];choices=[]
        for bi,(sb,gb,pb) in enumerate(routes):
            if sa==sb or ga==gb:continue
            if name=='Close':
                valid=dist[sa,sb]<=CLOSE_MAX_MOVES and dist[ga,gb]<=CLOSE_MAX_MOVES
            elif name=='Overlapping':valid=len(pa & pb)>=OVERLAP_MIN_CELLS
            else:valid=pa.isdisjoint(pb)
            if valid:
                cells=tuple(tuple(map(int,maze.coords[x])) for x in (sa,ga,sb,gb))
                if previous is None or cells!=tuple(previous):choices.append(bi)
        if choices:
            sb,gb,_=routes[int(rng.choice(choices))]
            return [tuple(map(int,maze.coords[x])) for x in (sa,ga,sb,gb)]
    raise ValueError('No pair of routes satisfies this case on the current map.')
