"""Run from project directory: python -m unittest -v tests"""

import threading
import unittest
import numpy as np

from config import DEFAULT_MAZE, EPS_VALUES
from experiments import ExperimentCancelled, monte_carlo
from inference import (ViterbiTracker, analyze_single_run, forward_filter_step,
                       manhattan_error, path_accuracy, viterbi_prefix)
from model import ALL_OBSERVATIONS, Maze, build_sensor_vectors, sample_run, sample_runs_batch


class MazeAndModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maze = Maze(DEFAULT_MAZE)

    def test_default_maze_42_connected(self):
        self.assertEqual(self.maze.n, 42)
        self.assertTrue(self.maze.is_connected())
        self.assertEqual(self.maze.T.shape, (42, 42))

    def test_transition_rows_and_legal_neighbors(self):
        np.testing.assert_allclose(self.maze.T.sum(axis=1), 1.0)
        self.assertTrue(np.allclose(np.diag(self.maze.T), 0))
        for i in range(self.maze.n):
            nonzeros = np.flatnonzero(self.maze.T[i])
            np.testing.assert_array_equal(np.sort(nonzeros), np.sort(self.maze.neighbors[i]))
            np.testing.assert_allclose(self.maze.T[i, nonzeros], 1.0 / len(nonzeros))

    def test_sensor_all_observations_probabilities_normalized(self):
        for eps in (0.0, 0.02, 0.20, 0.50, 1.0):
            O = build_sensor_vectors(self.maze, eps)
            self.assertEqual(O.shape, (16, 42))
            np.testing.assert_allclose(O.sum(axis=0), 1.0, atol=1e-14)
            self.assertTrue(np.all((O >= 0) & (O <= 1)))

    def test_sensor_exact_probabilities_for_four_bit_hamming_distance(self):
        eps = .2
        O = build_sensor_vectors(self.maze, eps)
        x = 0
        for code, obs in enumerate(ALL_OBSERVATIONS):
            d = int(np.count_nonzero(obs != self.maze.true_bits[x]))
            self.assertAlmostEqual(O[code, x], (1-eps)**(4-d)*eps**d)

    def test_invalid_maze_and_isolated_cells(self):
        with self.assertRaises(ValueError):
            Maze(('...', '..'))
        with self.assertRaises(ValueError):
            Maze(('#.#', '###'))

    def test_filter_belief_normalized_at_all_times(self):
        for eps in [0.0, 0.02, .2]:
            states, evidence = sample_run(self.maze, 40, eps, np.random.default_rng(7))
            O = build_sensor_vectors(self.maze, eps)
            belief = np.full(self.maze.n, 1/self.maze.n)
            for t, code in enumerate(evidence):
                belief = forward_filter_step(belief, self.maze.T, O[code], first=(t == 0))
                self.assertAlmostEqual(float(belief.sum()), 1)
                self.assertGreater(belief[states[t]], 0,
                                   'True robot must remain possible, even when eps=0')

    def test_zero_epsilon_no_all_zero_filter(self):
        states, evidence = sample_run(self.maze, 100, 0.0, np.random.default_rng(17))
        analysis = analyze_single_run(self.maze, states, evidence, 0.0)
        for belief in analysis['beliefs']:
            self.assertAlmostEqual(belief.sum(), 1.0)
            self.assertGreater(np.count_nonzero(belief), 0)

    def test_first_step_viterbi_equals_prior_times_likelihood_argmax(self):
        prior = np.full(self.maze.n, 1/self.maze.n)
        O = build_sensor_vectors(self.maze, 0.02)
        for observation in range(16):
            path = viterbi_prefix([observation], prior, self.maze.T, O)
            self.assertEqual(int(path[0]), int(np.argmax(prior * O[observation])))

    def test_prefix_backtracking_matches_recompute(self):
        actual, evidence = sample_run(self.maze, 25, .1, np.random.default_rng(31))
        prior = np.full(self.maze.n, 1/self.maze.n)
        O = build_sensor_vectors(self.maze, .1)
        tracker = ViterbiTracker(prior, self.maze.T, O)
        for t in range(1, 26):
            incremental = tracker.update(evidence[t - 1])
            fresh = viterbi_prefix(evidence[:t], prior, self.maze.T, O)
            np.testing.assert_array_equal(incremental, fresh)
            self.assertEqual(incremental.shape, (t,))

    def test_metrics(self):
        self.assertEqual(manhattan_error(self.maze.cell_index(0, 0),
                                         self.maze.cell_index(2, 2), self.maze), 4)
        self.assertAlmostEqual(path_accuracy([1, 2, 3, 4], [1, 0, 3, 0]), .5)

    def test_batch_sample_shape_and_valid_moves(self):
        states, evidence = sample_runs_batch(self.maze, 12, 20, .02,
                                             np.random.default_rng(10))
        self.assertEqual(states.shape, (12, 20))
        self.assertEqual(evidence.shape, (12, 20))
        self.assertTrue(np.all((evidence >= 0) & (evidence < 16)))
        for trajectory in states:
            for i, j in zip(trajectory[:-1], trajectory[1:]):
                self.assertGreater(self.maze.T[i, j], 0)

    def test_vectorized_monte_carlo_equals_single_path_for_one_run(self):
        # To isolate the RNG sampling, inject a single path from the batch
        # sampler, and compare vectorized experiment output with a reference
        # computed directly from the same random states/evidence.
        seed = 11
        eps = .05
        rng = np.random.default_rng(seed)
        actual, evidence = sample_runs_batch(self.maze, 1, 20, eps, rng)
        reference = analyze_single_run(self.maze, actual[0], evidence[0], eps)
        result = monte_carlo([eps], 1, 20, seed, self.maze)[eps]
        np.testing.assert_allclose(result['avg_error'], reference['errors'])
        np.testing.assert_allclose(result['avg_path_acc'], reference['accuracies'])

    def test_monte_carlo_reproducible_and_shapes(self):
        a = monte_carlo(EPS_VALUES, 12, 20, seed=5, maze=self.maze)
        b = monte_carlo(EPS_VALUES, 12, 20, seed=5, maze=self.maze)
        self.assertEqual(set(a), set(EPS_VALUES))
        for eps in EPS_VALUES:
            self.assertEqual(a[eps]['t'].shape, (20,))
            np.testing.assert_array_equal(a[eps]['avg_error'], b[eps]['avg_error'])
            np.testing.assert_array_equal(a[eps]['avg_path_acc'], b[eps]['avg_path_acc'])
            self.assertTrue(np.all((a[eps]['avg_path_acc'] >= 0) & (a[eps]['avg_path_acc'] <= 1)))

    def test_cancel_worker(self):
        event = threading.Event()
        event.set()
        with self.assertRaises(ExperimentCancelled):
            monte_carlo([0.02], 100, 40, cancel_event=event)


if __name__ == '__main__':
    unittest.main(verbosity=2)
