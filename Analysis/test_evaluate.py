"""Small exact checks for the CSV interface."""

import csv, unittest, itertools
from pathlib import Path
import numpy as np
from evaluate import evaluate, decompose


class Tests(unittest.TestCase):
    def setUp(self):
        with Path(__file__).with_name("example.csv").open() as f:
            self.rows = list(csv.DictReader(f))

    def test_components(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 1])
        x = np.repeat([0.9, 0.1], 5)
        v = decompose(y, x, [list(range(5)), list(range(5, 10))])
        np.testing.assert_allclose(v, [0.8, 8 / 25, 0.5, 16 / 17, 4 / 25, 16 / 25])

    def test_coverage(self):
        d = evaluate(self.rows, draws=100)
        self.assertEqual(d["continuous"]["eligible_pairs"], 3)
        self.assertEqual(d["binary"]["eligible_pairs"], 2)
        self.assertEqual(d["reversals"]["orientation_expectation"]["E"], 0.5)
        self.assertEqual(d["reversals"]["recovery"]["E"], 1)
        self.assertEqual(d["reversals"]["recovery"]["RNA-free"], 0)
        self.assertEqual(d["binary"]["paired_intervals_E_minus"]["RNA-free"], [0.5, 0.5])
        self.assertEqual(evaluate(self.rows, tol=1.0)["reversals"]["recovery"]["E"], 0)
        repeat = self.rows + [dict(self.rows[0], record="7", label="0")]
        self.assertEqual(evaluate(repeat)["binary"]["eligible_pairs"], 1)
        self.assertEqual(evaluate(repeat)["continuous"]["eligible_pairs"], 3)
        self.assertEqual(evaluate(repeat)["reversals"]["supported_folds"], 0)

    def test_orientation(self):
        # Exhaustively assign a fixed number of positives for line A, leaving predicted signs unchanged.
        for n in range(2, 7):
            for m in range(1, n):
                for u in range(n + 1):
                    for v in range(n - u + 1):
                        signs = [1] * u + [-1] * v + [0] * (n - u - v)
                        hits = []
                        for subset in itertools.combinations(range(n), m):
                            hits.append(
                                sum(
                                    signs[i] == 1 and signs[j] == -1
                                    for i in subset
                                    for j in range(n)
                                    if j not in subset
                                )
                                / (m * (n - m))
                            )
                        self.assertAlmostEqual(np.mean(hits), u * v / (n * (n - 1)))

    def test_invalid(self):
        for other in (
            self.rows[:1],
            [dict(self.rows[0], E="nan")],
            [dict(self.rows[0], schedule="2")],
        ):
            with self.assertRaises(ValueError):
                evaluate(self.rows + other)


if __name__ == "__main__":
    unittest.main()
