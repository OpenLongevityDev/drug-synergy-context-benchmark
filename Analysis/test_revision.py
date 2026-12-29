"""Small independent checks on the additional analyses. No study data required."""

from itertools import product, permutations, combinations
import unittest
import numpy as np
from order_audit import counts, core, sample_changes, unit_table
from block_stability import transition_matrix, repeated_order
from anchored_predictions import pair_fit, ridge_effect, calibrated_weight
from auc_diagnostic import change
from match_assignments import mappings, evaluate as assignments
from frequency_correction import slope
from score_components import components
from evaluate import evaluate


class Tests(unittest.TestCase):
    def test_scales_preserve_order_and_ties(self):
        from auc_diagnostic import rescale, scale_checks

        x = np.array([0.0, 1.0e-30, 1.0, 1.0, 0.04, 0.08])
        other = np.array([0.3, 0.3, 0.1, 0.1, 0.5, 0.5])
        index = np.array([0, 0, 1, 1, 2, 2])
        y = np.array([0, 1, 0, 1, 1, 0])
        scaled, rank = rescale(x)
        np.testing.assert_equal(rank, [1, 2, 5.5, 5.5, 3, 4])
        self.assertAlmostEqual(scaled.std(), 1.0)
        self.assertLess(scaled[0], scaled[1])
        for r in scale_checks(y, x, other, index):
            for suffix in ["", "unit_sd_", "midrank_"]:
                self.assertAlmostEqual(
                    r["difference"], r[suffix + "pair_part"] + r[suffix + "deviation_part"]
                )

    def test_centre(self):
        from centre_calibration import centred, correct

        pair = np.array([1, 1, 1, 1, 2, 3, 3, 3, 1, 2, 3, 4])
        origin = np.array([1, 1, 2, 3, 2, 1, 2, 3, 4, 5, 4, 8])
        x = np.array([0.0, 6.0, 2.0, 4.0, 11.0, 0.3, 0.3, 0.3, 9.0, 12.0, 0.3, 1.0])
        v, n = centred(pair, origin, x, 8)
        np.testing.assert_equal(n, [2, 2, 2, 2, 0, 2, 2, 2, 3, 1, 3, 0])
        np.testing.assert_allclose(
            v, [-3.0, 3.0, -1.5, 1.5, 0.0, 0.0, 0.0, 0.0, 6.0, 1.0, 0.0, 0.0], atol=1.0e-14
        )
        # A constant offset specific to the combination is removed exactly.
        np.testing.assert_allclose(centred(pair, origin, x + pair, 8)[0], v, atol=1.0e-14)
        z = x.copy()
        z[9:] += 100
        out = [correct("MatchMaker", pair, origin, q, np.full(len(x), 0.5), x[:8]) for q in (x, z)]
        self.assertEqual(out[0][0][0], out[1][0][0])
        self.assertEqual(out[0][2], out[1][2])

    def test_disjoint_block_draws(self):
        for a, b in [([1, 1, 3], [0, 2, 2, 7]), ([True, False], [True, True]), ([0, 5], [0, 5])]:
            tab = np.zeros((3, 3))
            for (p, q), (r, s) in product(permutations(a, 2), permutations(b, 2)):
                tab[1 + (p > r) - (p < r), 1 + (q > s) - (q < s)] += 1
            np.testing.assert_allclose(transition_matrix(a, b), tab / tab.sum())
        values = {"X": {1: [11, 13], 2: [-1, 4]}, "Y": {1: [0, 1], 2: [12, 23]}}
        row = repeated_order("screen", values)[1]
        self.assertEqual(row["both_orders_repeat"], 1.0)
        self.assertEqual(row["reversed_directions"], 0.0)

    def test_crossings_against_direct_enumeration(self):
        # Exhaust each assignment of strict observed directions and predicted signs
        # including ties. In particular retain dyads with no actual reversal.
        for n in range(2, 6):
            sign = np.array(list(product([-1, 0, 1], repeat=n))).T
            for y in product([False, True], repeat=n):
                seen = np.asarray(y)
                tab = (
                    np.zeros(n, int),
                    np.array([[0, 1]]),
                    np.c_[np.arange(n), np.full(n, n)],
                    seen,
                    sign,
                )
                actual = counts(tab)
                expect = {
                    k: np.zeros(sign.shape[1], int)
                    for k in (
                        "hit",
                        "reverse",
                        "miss",
                        "tie",
                        "false",
                        "stable_correct",
                        "stable_opposite",
                        "stable_tie",
                    )
                }
                for i, j in combinations(range(n), 2):
                    for z, (u, v) in enumerate(zip(sign[i], sign[j])):
                        concord = ((u > 0) == y[i], (v > 0) == y[j])
                        if y[i] != y[j]:
                            k = (
                                "tie"
                                if not u * v
                                else "hit"
                                if all(concord)
                                else "miss"
                                if any(concord)
                                else "reverse"
                            )
                        else:
                            k = (
                                "stable_tie"
                                if not u * v
                                else "stable_correct"
                                if all(concord)
                                else "false"
                                if any(concord)
                                else "stable_opposite"
                            )
                        expect[k][z] += 1
                for k, v in expect.items():
                    np.testing.assert_equal(actual[k][0], v)
                if len(set(y)) == 2:
                    val = core(actual)
                    possible = []
                    for where in combinations(range(n), sum(y)):
                        other = [j for j in range(n) if j not in where]
                        possible.append(
                            np.mean(
                                [(sign[i] > 0) & (sign[j] < 0) for i in where for j in other],
                                axis=0,
                            )
                        )
                    np.testing.assert_allclose(val["expectation"], np.mean(possible, axis=0))

    def test_joint_deletions_direct(self):
        gen = np.random.default_rng(42)
        r = np.repeat([0, 1, 2], 6)
        o = np.array([[0, 1], [1, 2], [0, 3]])
        d = np.tile([[0, 1], [1, 2], [2, 3], [2, 4], [1, 5], [0, 5]], (3, 1))
        y = np.tile([True, False, True, False, True, False], 3)
        tables = [(r, o, d, y, gen.integers(-1, 2, (18, 9))) for _ in range(3)]
        n = 101
        result = sample_changes(tables, "example", n, 440)
        rng = np.random.default_rng(440)
        origins = rng.random((n, 4)) < 0.9
        drugs = rng.random((n, 6)) < 0.9
        z = []
        for origin, drug in zip(origins, drugs):
            ok = origin[o[r]].all(1) & drug[d].all(1)
            try:
                a = np.mean([core(counts(t, keep=ok))["excess"] for t in tables], axis=0)
            except ValueError:
                continue
            z.append(np.mean(a[:3] - a[6:]))
        self.assertEqual(len(z), result["supported"])
        np.testing.assert_allclose(
            np.quantile(z, [0.025, 0.5, 0.975]),
            [result[k] for k in ("p025", "median", "p975")],
            atol=1.0e-14,
        )

    def test_score_decomposition(self):
        g = np.repeat([0, 1, 2], [2, 2, 1])
        y = np.array([0, 1, 0, 1, 0])
        x = np.array([1.0, 2.0, -3.0, 3.0, 5.0])
        b = components(y, x, g)
        self.assertAlmostEqual(b["mse"], b["pair_mean_mse"] + b["within_mse"])
        self.assertAlmostEqual(
            b["within_mse"], b["target_variance"] + b["score_variance"] - b["twice_covariance"]
        )
        for record in change(y, x + np.array([3, 3, 2, 2, 1]), x, g):
            self.assertAlmostEqual(record["deviation_part"], 0)
            self.assertAlmostEqual(record["pair_part"], record["difference"])
        for record in change(y, x + np.array([-4, 4, 0, 0, 0]), x, g):
            self.assertAlmostEqual(record["pair_part"], 0)
            self.assertAlmostEqual(record["deviation_part"], record["difference"])

    def test_fit_calibration_separation(self):
        p = np.array([0, 0, 0, 1, 1, 2])
        c = np.array([0, 0, 1, 0, 1, 2])
        t = np.array([0.0, 2.0, 5.0, 4.0, 8.0, 99999.0])
        mu, active, res = pair_fit(p, c, t, np.arange(5))
        np.testing.assert_allclose(mu, [3.0, 3.0, 3.0, 6.0, 6.0, 4.5])
        np.testing.assert_allclose(res, [-2.0, 2.0])
        x = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 5.0]])
        h = ridge_effect(x, active, res)
        np.testing.assert_allclose(h, [-4 / 3, 4 / 3, 4])
        np.testing.assert_allclose(ridge_effect(x, np.array([0]), np.array([3.0])), [0, 0, 0])
        a = np.array([2.0, -1.0, 1.0])
        b = np.array([4.0, 1.0, 0.0])
        self.assertAlmostEqual(calibrated_weight(a, b, a + 0.25 * (b - a)), 0.25)
        self.assertEqual(calibrated_weight(a, b, a + 2 * (b - a)), 1.0)
        self.assertEqual(calibrated_weight(a, b, a - (b - a)), 0.0)
        self.assertEqual(calibrated_weight(a, a, b), 0.0)
        self.assertEqual(slope(a, b - a, a + 2 * (b - a), True), 1.0)
        self.assertEqual(slope(a, b - a, a + 2 * (b - a), False), 2.0)

    def test_profile_grid_direct(self):
        a, b = np.indices((4, 4)).reshape(2, -1)
        keep = np.arange(16) != 14
        a, b = a[keep], b[keep]
        target = np.array([[0, 8, 11, 13], [15, 0, 12, 9], [3, 12, 4, 0], [1, 7, 9, 13]])[a, b]
        u = unit_table(
            a, b, b, target > 10, np.zeros((len(a), 3)), np.c_[a, a + 6], np.zeros(len(a)), target
        )
        gen = np.random.default_rng(42)
        look = gen.integers(-2, 3, (4, 4, 3))
        assign = mappings(4, 40, gen)
        self.assertFalse((assign[1:] == np.arange(4)).any())
        fast = assignments(u, np.arange(4), look, assign)
        for perm, result in zip(assign, fast):
            rows = [
                dict(
                    fold="1",
                    schedule=str(k),
                    record=str(i),
                    drug_a=str(pair),
                    drug_b=str(pair + 6),
                    cell=str(c),
                    origin=str(c),
                    response=str(y),
                    label=str(int(y > 10)),
                    E=str(look[pair, perm[c], k]),
                    Reassigned="0",
                    **{"RNA-free": "0"},
                )
                for k in range(3)
                for i, (pair, c, y) in enumerate(zip(a, b, target))
            ]
            q = evaluate(rows)
            direct = [q[j]["concordance"]["E"] for j in ["continuous", "binary"]]
            direct.extend(
                q["reversals"][key]["E"]
                for key in ("recovery", "orientation_expectation", "excess")
            )
            np.testing.assert_allclose(result, direct, atol=1.0e-14)

    def test_independent_csv_counts(self):
        rows = []
        for p, (y, e) in enumerate(zip([1, 0, 1], [1, -1, -1])):
            for c in (0, 1):
                rows.append(
                    dict(
                        fold="1",
                        schedule="s",
                        record=f"{p}-{c}",
                        drug_a="A",
                        drug_b=str(p),
                        cell=str(c),
                        origin=str(c),
                        label=str(y ^ c),
                        E=str(e * (1 - c)),
                        Reassigned="1",
                        **{"RNA-free": "0"},
                    )
                )
        r = evaluate(rows)
        d = r["reversals"]
        self.assertEqual(d["crossings"], 2)
        self.assertEqual(d["stable_events"], 1)
        self.assertEqual(d["event_switch_rate_when_changed"]["E"], 0.5)
        self.assertEqual(d["event_false_switch_rate_when_stable"]["E"], 1)
        self.assertIsNone(d["event_directional_precision"]["RNA-free"])
        self.assertAlmostEqual(d["excess_E_minus"]["Reassigned"], 0.5 - 1 / 3)
        c = r["pooled_auc_components_E_minus"]["RNA-free"]
        self.assertAlmostEqual(
            c["pair_fold_mean"] + c["deviation"], r["pooled_E_minus"]["RNA-free"]
        )
        only_stable = evaluate(rows[:2] + rows[4:])["reversals"]
        self.assertEqual(only_stable["crossings"], 0)
        self.assertEqual(only_stable["event_false_switch_rate_when_stable"]["E"], 1)


if __name__ == "__main__":
    unittest.main()
