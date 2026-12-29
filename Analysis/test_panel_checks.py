"""Small independent checks for the aggregate and panel diagnostics."""
import unittest
from itertools import permutations

import numpy as np

from audit_workbook import pooled_metrics
from panel_checks import common_scores, deletions, metric_counts


def direct(y, s, d):
    """Literal record comparisons. No sorting or score-block representation."""
    pos, neg = s[y == 1], s[y == 0]
    auc = np.mean([float(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    ap = np.mean([np.mean(y[s >= a]) for a in pos])
    f1 = np.mean([2 * np.sum((y == k) & (d == k)) /
                  (np.sum(y == k) + np.sum(d == k)) for k in (0, 1)])
    return np.array([f1, auc, ap])


class PanelTests(unittest.TestCase):
    def test_exact_ties_and_record_order(self):
        y, s, d = (np.array(r) for r in ([1, 0, 1, 0], [3, 3, 1, -2], [1, 1, 0, 0]))
        expected = [0.5, 0.625, (0.5 + 2/3) / 2]
        for ids in permutations(range(4)):
            i = list(ids)
            counts = metric_counts(y[i], s[i], d[i])
            np.testing.assert_allclose(pooled_metrics(counts), expected, atol=1e-14)
            self.assertEqual(counts["twice_wins"], 5)

    def test_omissions(self):
        rng = np.random.default_rng(16)
        y = np.arange(60) % 2
        g = np.arange(60) % 7
        drugs = rng.integers(0, 8, (2, len(y)))
        drops = [np.array([], dtype=int)]
        drops.extend(np.flatnonzero(g == k) for k in np.unique(g))
        drops.extend(np.flatnonzero((drugs == k).any(0)) for k in np.unique(drugs))
        for score in [np.ones(len(y)), rng.integers(-2, 4, len(y)), rng.normal(size=len(y))]:
            d = (score > 0).astype(int)
            vals = deletions(y, score, d, drops)
            for ids, observed in zip(drops, vals, strict=True):
                subset = [np.delete(x, ids) for x in (y, score, d)]
                reference = direct(*subset)
                np.testing.assert_allclose(observed, reference, rtol=0, atol=1e-14)
                np.testing.assert_allclose(pooled_metrics(metric_counts(*subset)), reference,
                                           rtol=0, atol=1e-14)

    def test_invalid_totals(self):
        row = dict(tp=1, tn=1, fp=0, fn=0, precision_sum=1.0, twice_wins=2)
        for k, v in (("tn", 0), ("tp", -1), ("fp", 1.5), ("precision_sum", 2),
                     ("twice_wins", 3), ("precision_sum", np.nan)):
            with self.assertRaises(ValueError):
                pooled_metrics({**row, k: v})

    def test_shared_line_order_midrank(self):
        # Both combinations receive equal weight, even for an unbalanced query set.
        grid = np.array([[10, 10, 7], [1, 2, 3]], dtype=float)[:, :, None]
        ix = np.array([2, 0, 0, 1, 2, 0])
        means, rank = common_scores(grid, ix)
        expected = np.array([[2.5, 2.5, 1], [1, 2, 3]]).mean(0)
        np.testing.assert_array_equal(means[:, 0], np.array([5.5, 6, 5])[ix])
        np.testing.assert_array_equal(rank[:, 0], (2 * expected[ix] - 4) * 2)
        for actual, ref in zip(common_scores(grid[::-1], ix), (means, rank), strict=True):
            np.testing.assert_array_equal(actual, ref)



class ReducedTests(unittest.TestCase):
    def test_signed_contrasts(self):
        from make_reduced import encode
        p = np.array([0, 0, 1])
        wins = np.tile([1, 0, 0.5, 0, 0, 0, 1, 1, 1], (3, 1))
        data = encode((p, p + 3, p, p + 1, p + 9, wins))
        np.testing.assert_array_equal(data[:, 4], [2, 2, 1])
        np.testing.assert_array_equal(data[:, 5:], np.tile([3, 0, 6], (3, 1)))
        self.assertEqual(data.dtype.kind, "i")

    def test_three_informative_combinations(self):
        from make_reduced import crossing
        from audit_reduced import reversals
        groups = {(1, 2): ([np.ones(10), -np.ones(10)], [np.ones(10)]),
                  (2, 3): ([np.ones(10)], [])}
        data = crossing(groups, 0)
        # One of two reversals is correctly predicted. Two of three combinations
        # favour the same line, giving expectation 2 × 1 / (3 × 2).
        row = dict(model="example", eligible_dyads=5, comparisons=10, correct=.5,
                   opposite=0, unchanged=.5, tie=0, predicted_switch=.5, random_assignment=1/3)
        reversals([data]*5, [row]*4)
        with self.assertRaises(AssertionError):
            reversals([data]*5, [{**row, "random_assignment": .25}]*4)


if __name__ == "__main__":
    unittest.main()
