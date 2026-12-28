"""Small synthetic checks for the protocol. No study records are required."""

from itertools import combinations
import unittest

import numpy as np

from pair_history import predict
from pooled import metrics
from reversals import evaluate as recovery
from splits import rotations, SETTINGS


class ProtocolTests(unittest.TestCase):
    def test_splits_and_reassignment(self):
        # A duplicate origin and two drugs with the same connectivity are deliberate.
        cg = np.array([f"o{i}" for i in range(10)] + ["o0", ""])
        dg = np.array([f"d{i}" for i in range(10)] + ["d0", ""])
        a, b, c = np.array(
            [(a, b, c) for a, b in combinations(range(len(dg)), 2) for c in range(len(cg))]
        ).T
        data = dict(cell_groups=cg, drug_groups=dg, da=a, db=b, ci=c)
        invalid = (dg[a] == dg[b]) | (dg[a] == "") | (dg[b] == "") | (cg[c] == "")
        folds = list(rotations(data))
        self.assertEqual(len(folds), 5)
        for k, s in enumerate(folds):
            self.assertTrue(all(len(s[r]) for r in SETTINGS))
            indices = np.concatenate([s[n] for n in ("fit", "cal", "excluded", *SETTINGS)])
            np.testing.assert_array_equal(np.sort(indices), np.arange(len(a)))
            self.assertTrue(set(np.flatnonzero(invalid)) <= set(s["excluded"]))
            fit = s["fit"]
            fit_cells = set(cg[c[fit]])
            fit_drugs = set(dg[a[fit]]) | set(dg[b[fit]])
            self.assertFalse(fit_cells.intersection(cg[c[s["cal"]]]))
            novel = ~np.isin(dg, list(fit_drugs))
            for j, name in enumerate(SETTINGS):
                idx = s[name]
                np.testing.assert_array_equal(
                    novel[a[idx]].astype(int) + novel[b[idx]], (0, 1, 2, 1, 2)[j]
                )
                self.assertTrue((np.isin(cg[c[idx]], list(fit_cells)) == (j in (1, 2))).all())
            p = s["profile_permutation"]
            for role in ("fit", "cal", SETTINGS[0]):
                pool = np.unique(c[s[role]])
                np.testing.assert_array_equal(np.sort(p[pool]), pool)
                self.assertTrue((p[pool] != pool).all())
            again = list(rotations({**data, "da": b, "db": a}))[k]
            for key, val in s.items():
                np.testing.assert_array_equal(val, again[key])

    def test_pair_history(self):
        data = dict(
            da=np.array([0, 1, 1, 2, 0, 2, 0, 3]),
            db=np.array([1, 0, 0, 3, 1, 3, 1, 0]),
            ci=np.array([0, 0, 1, 0, 2, 2, 3, 3]),
            target=np.array([1.0, 1.0, 0.0, 0.0, 1.0, 0.0, np.nan, np.nan]),
        )
        split = dict(fit=np.arange(4), cal=np.arange(4, 6), held=np.arange(6, 8))
        r = predict(data, split, binary=True)
        # Repeated positives in cell 0 count once. Unseen pair gets the three-unit mean.
        np.testing.assert_allclose(r["score"], [0.5, 1 / 3])
        np.testing.assert_array_equal(r["seen_pair"], [True, False])
        y = 10 + data["target"]
        continuous = {**data, "target": np.stack((y, -y, -y), axis=1)}
        ref = predict(continuous, split, binary=False)
        np.testing.assert_array_equal(ref["decision"], r["decision"])
        np.testing.assert_allclose(ref["score"], r["score"])
        with self.assertRaises(ValueError):
            predict(data, {**split, "held": np.array([0, 7])}, binary=True)

    def test_tied_metrics(self):
        y = np.array([0, 0, 1, 1])
        np.testing.assert_allclose(metrics(y, np.ones(4), np.zeros(4)), [1 / 3, 0.5, 0.5])

    def test_reversal_expectation_is_condition_specific(self):
        # Each column represents one fitted score vector. The two sets of
        # combinations are oriented towards the respective observed positive line.
        groups = {
            (0, 1): (
                [np.array([1.0, 1.0]), np.array([1.0, 0.0])],
                [np.array([1.0, 1.0]), np.array([1.0, 0.0])],
            )
        }
        v, _, dyads, crossings = recovery(groups, 0)
        self.assertEqual((dyads, crossings), (1, 4))
        np.testing.assert_allclose(v[:, 0], [1.0, 0.25])
        np.testing.assert_allclose(v[:, 5], [4 / 12, 1 / 12])
        self.assertTrue((recovery(groups, 1.0)[0][:, [0, 5]] == 0).all())


if __name__ == "__main__":
    unittest.main()
