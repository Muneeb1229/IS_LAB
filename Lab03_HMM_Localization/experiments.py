"""High-throughput, fully vectorized-across-runs Monte Carlo experiment."""

import numpy as np
from config import DEFAULT_MAZE, EPS_VALUES, N_RUNS, N_STEPS, DEFAULT_SEED
from model import Maze, build_sensor_vectors, sample_runs_batch
from inference import log_probabilities


class ExperimentCancelled(Exception):
    """Raised when a worker's cancel Event is set."""


def monte_carlo(eps_list=EPS_VALUES, n_runs=N_RUNS, n_steps=N_STEPS,
                seed=DEFAULT_SEED, maze=None, progress=None, cancel_event=None):
    """Return {eps: {'t', 'avg_error', 'avg_path_acc'}}, with arrays (n_steps,).

    Each epsilon gets independent trajectories; sensor flips are independent.
    Runs are processed in one NumPy batch PER epsilon. Viterbi is updated once
    per scan, then backtracked at every prefix (not by truncating a final path).
    Matplotlib and Tkinter are NEVER touched by this worker-safe function.

    progress(done,total) may be called from a worker thread.
    """
    if maze is None:
        maze = Maze(DEFAULT_MAZE)
    n_runs, n_steps = int(n_runs), int(n_steps)
    if n_runs < 1 or n_steps < 1:
        raise ValueError('n_runs and n_steps must be positive.')
    eps_list = tuple(float(e) for e in eps_list)
    if not eps_list:
        raise ValueError('Choose at least one epsilon value.')
    rng = np.random.default_rng(seed)
    prior = np.full(maze.n, 1.0 / maze.n)
    log_prior = log_probabilities(prior)
    log_T = log_probabilities(maze.T)
    results = {}
    total = len(eps_list) * n_steps
    rows = np.arange(n_runs)

    for eps_idx, eps in enumerate(eps_list):
        if cancel_event is not None and cancel_event.is_set():
            raise ExperimentCancelled()
        O = build_sensor_vectors(maze, eps)
        logO = log_probabilities(O)
        actual, evidence = sample_runs_batch(maze, n_runs, n_steps, eps, rng)
        beliefs = np.broadcast_to(prior, (n_runs, maze.n)).copy()
        delta = None
        backpointers = []
        avg_error = np.empty(n_steps, dtype=np.float64)
        avg_path_acc = np.empty(n_steps, dtype=np.float64)

        for t in range(n_steps):
            if cancel_event is not None and cancel_event.is_set():
                raise ExperimentCancelled()
            obs_likelihood = O[evidence[:, t]]  # (run, state)
            # At scan 1, X1 ~ uniform; at later scans predict with P(Xt|Xt-1).
            if t:
                beliefs = beliefs @ maze.T
            beliefs *= obs_likelihood
            normalizer = beliefs.sum(axis=1, keepdims=True)
            if np.any(normalizer <= 0):
                raise ValueError('Generated observations unexpectedly have zero likelihood.')
            beliefs /= normalizer
            est = np.argmax(beliefs, axis=1)
            avg_error[t] = np.mean(maze.distance_matrix[est, actual[:, t]])

            # Viterbi: vectorize over (run, previous_state, next_state).
            if t == 0:
                delta = log_prior[None, :] + logO[evidence[:, t]]
            else:
                scores = delta[:, :, None] + log_T[None, :, :]
                psi = np.argmax(scores, axis=1).astype(np.int16)
                delta = np.take_along_axis(scores, psi[:, None, :], axis=1)[:, 0, :]
                delta += logO[evidence[:, t]]
                backpointers.append(psi)

            # Recompute CURRENT prefix path: backtrack this prefix's endpoint.
            endpoint = np.argmax(delta, axis=1)
            matches = (endpoint == actual[:, t]).astype(np.int32)
            for k in range(t - 1, -1, -1):
                endpoint = backpointers[k][rows, endpoint]
                matches += (endpoint == actual[:, k])
            avg_path_acc[t] = np.mean(matches / (t + 1))
            if progress is not None:
                progress(eps_idx * n_steps + t + 1, total)

        results[eps] = {'t': np.arange(1, n_steps + 1),
                        'avg_error': avg_error, 'avg_path_acc': avg_path_acc}
    return results
