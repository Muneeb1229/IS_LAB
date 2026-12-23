"""HMM forward filtering, LOG-domain prefix Viterbi, and both metrics."""

import numpy as np


def forward_filter_step(previous, T, sensor_likelihood, first=False):
    """PREDICT -> UPDATE -> NORMALIZE.

    first=True uses the X1 prior directly, because the first scan occurs
    before any transition. For t>=2, prediction is T.T @ belief.
    Filtering's multiplication by O_e is diag(O_e) @ predicted, without
    constructing an expensive diagonal matrix.
    """
    predicted = previous if first else T.T @ previous
    posterior_unnormalized = predicted * sensor_likelihood
    total = posterior_unnormalized.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError('Impossible observation sequence under this HMM (zero probability).')
    return posterior_unnormalized / total


def log_probabilities(arr):
    """Keep impossible transitions/emissions at -inf, never log(0) warnings."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.log(arr)


class ViterbiTracker:
    """Incremental Viterbi DP, followed by NEW backtracking at EVERY prefix.

    Re-running the full DP from scratch for e[1:t] on every t would give
    exactly the same result. Because the DP for t is a sufficient summary of
    the prefix, caching it saves work. Crucially, the earlier estimated
    states MAY CHANGE when later observations arrive, so do not truncate
    a final T=40 Viterbi path to represent earlier prefixes.
    """

    def __init__(self, prior, T, sensor_vectors):
        self.log_prior = log_probabilities(np.asarray(prior, dtype=np.float64))
        self.log_T = log_probabilities(np.asarray(T, dtype=np.float64))
        self.log_O = log_probabilities(np.asarray(sensor_vectors, dtype=np.float64))
        self.delta = None
        self.backpointers = []
        self.time = 0

    def update(self, observation):
        observation = int(observation)
        if self.delta is None:
            self.delta = self.log_prior + self.log_O[observation]
        else:
            scores = self.delta[:, None] + self.log_T
            psi = np.argmax(scores, axis=0).astype(np.int32)
            self.delta = scores[psi, np.arange(scores.shape[1])] + self.log_O[observation]
            self.backpointers.append(psi)
        self.time += 1
        if np.all(np.isneginf(self.delta)):
            raise ValueError('No feasible Viterbi path for the evidence prefix.')
        return self.prefix_path()

    def prefix_path(self):
        """Backtrack from the best END state for the CURRENT prefix only."""
        if self.time == 0:
            return np.empty(0, dtype=np.int32)
        path = np.empty(self.time, dtype=np.int32)
        path[-1] = np.argmax(self.delta)
        for k in range(self.time - 2, -1, -1):
            path[k] = self.backpointers[k][path[k + 1]]
        return path


def viterbi_prefix(observations, prior, T, sensor_vectors):
    """Compute best path for exactly this observation PREFIX (not a suffix)."""
    tracker = ViterbiTracker(prior, T, sensor_vectors)
    for evidence in observations:
        tracker.update(evidence)
    return tracker.prefix_path()


def manhattan_error(estimated_state, actual_state, maze):
    a = maze.coords[int(estimated_state)]
    b = maze.coords[int(actual_state)]
    return int(np.abs(a.astype(int) - b.astype(int)).sum())


def path_accuracy(actual_path, predicted_path):
    a = np.asarray(actual_path)
    p = np.asarray(predicted_path)
    if len(a) == 0 or a.shape != p.shape:
        raise ValueError('Actual and predicted paths must have identical nonempty shapes.')
    return float(np.mean(a == p))


def analyze_single_run(maze, states, observations, eps):
    """Run filtering and prefix-specific Viterbi for a fixed trajectory."""
    from model import build_sensor_vectors
    O = build_sensor_vectors(maze, eps)
    prior = np.full(maze.n, 1.0 / maze.n, dtype=np.float64)
    belief = prior.copy()
    tracker = ViterbiTracker(prior, maze.T, O)
    data = {'beliefs': [], 'estimates': [], 'viterbi_paths': [],
            'errors': [], 'accuracies': []}
    for t, e in enumerate(observations):
        belief = forward_filter_step(belief, maze.T, O[int(e)], first=(t == 0))
        vpath = tracker.update(e)
        est = int(np.argmax(belief))
        data['beliefs'].append(belief.copy())
        data['estimates'].append(est)
        data['viterbi_paths'].append(vpath)
        data['errors'].append(manhattan_error(est, states[t], maze))
        data['accuracies'].append(path_accuracy(states[:t + 1], vpath))
    return data
