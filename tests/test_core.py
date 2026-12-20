import random
import unittest
from fractions import Fraction as Fr

from segcert_lab.core import (
    B_enclosure,
    Certificate,
    aggregate_groups,
    bootstrap_percentile,
    certificate,
    classify,
    fixed_share_vertex_min,
    fixed_share_vertices,
    gen_pair,
    gen_panel,
    gradient_at_ones,
    gradient_sign_search,
    lead,
    linear_lead,
    linear_threshold,
    max_share_change,
    prop2_models,
    prop2_thresholds,
    share_range,
    unit_scores,
    vertex_min,
)


class TestLeadAndLinear(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(3)
        self.m = gen_pair(self.rng, 8, 3, 0.72, 0.68)

    def test_homogeneity(self):
        w = [Fr(i + 2, 3) for i in range(8)]
        self.assertEqual(lead(self.m, w),
                         lead(self.m, [3 * x for x in w]))

    def test_gradient_sums_zero(self):
        self.assertEqual(sum(gradient_at_ones(self.m)), 0)

    def test_unit_scores_mean_is_D(self):
        p = unit_scores(self.m)
        self.assertEqual(sum(p) / 8, lead(self.m, [Fr(1)] * 8))

    def test_linear_matches_gradient_first_order(self):
        # F_lin(1 + eps * d) - D over eps -> (g.d) / mean-normalisation:
        # exact identity sum w_i p_i / sum w_i with p_i = D + n g_i.
        g = gradient_at_ones(self.m)
        w = [Fr(1) + Fr(i - 3, 10) for i in range(8)]
        D = lead(self.m, [Fr(1)] * 8)
        expect = D + 8 * sum(g[i] * w[i] for i in range(8)) / sum(w)
        self.assertEqual(linear_lead(self.m, w), expect)

    def test_linear_threshold_sign(self):
        m = self.m
        if lead(m, [Fr(1)] * 8) <= 0:
            m = [m[1], m[0]]
        lam = linear_threshold(m)
        if lam is not None and lam > 1:
            # at Lambda_lin some vertex weighting makes F_lin exactly 0
            p = unit_scores(m)
            w = [lam if p[i] < 0 else Fr(1) for i in range(8)]
            self.assertEqual(linear_lead(m, w), 0)

    def test_share_range(self):
        lo, hi = share_range(Fr(1, 4), 2)
        self.assertEqual((lo, hi), (Fr(1, 7), Fr(2, 5)))  # 14.29%..40%
        self.assertAlmostEqual(max_share_change(2), 0.1716, places=3)


class TestProp2(unittest.TestCase):
    def test_table_h18(self):
        self.assertEqual(prop2_thresholds(1, 18),
                         (Fr(400, 279), Fr(41, 21), Fr(11, 6)))
        self.assertEqual(prop2_thresholds(-1, 18),
                         (Fr(400, 279), Fr(41, 21), Fr(19, 9)))

    def test_table_h14(self):
        self.assertEqual(prop2_thresholds(1, 14),
                         (Fr(400, 99), Fr(21), Fr(6)))
        self.assertEqual(prop2_thresholds(-1, 14),
                         (Fr(400, 99), Fr(21), None))

    def test_same_pooled_and_gradient(self):
        for h in (18, 14):
            a, b = prop2_models(1, h), prop2_models(-1, h)
            for j in range(2):
                for k in range(3):
                    self.assertEqual(sum(a[j][k][0]), sum(b[j][k][0]))
                    self.assertEqual(sum(a[j][k][1]), sum(b[j][k][1]))
            self.assertEqual(gradient_at_ones(a), gradient_at_ones(b))
            self.assertEqual(lead(a, [Fr(1)] * 2), lead(b, [Fr(1)] * 2))

    def test_signs_differ_at_two_h18(self):
        self.assertLess(lead(prop2_models(1, 18), [Fr(1), Fr(2)]), 0)
        self.assertGreater(lead(prop2_models(-1, 18), [Fr(1), Fr(2)]), 0)

    def test_threshold_is_exact_crossing(self):
        for s, h in ((1, 18), (-1, 18), (1, 14)):
            _, _, lam = prop2_thresholds(s, h)
            # eta = -rho at w = (1, lam) up to scale
            self.assertEqual(lead(prop2_models(s, h), [Fr(1), lam]), 0)


class TestCertificate(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(7)
        self.m = gen_pair(self.rng, 8, 3, 0.72, 0.68)

    def test_minorant_valid_random_points(self):
        for paired in (True, False):
            cert = certificate(self.m, 2, paired=paired)
            for _ in range(60):
                w = [Fr(self.rng.randint(4, 8), 4) for _ in range(8)]
                self.assertLessEqual(cert.P(w), lead(self.m, w))

    def test_minorant_touches_at_anchor(self):
        cert = certificate(self.m, 2, paired=True)
        self.assertEqual(cert.P(cert.v), lead(self.m, cert.v))

    def test_diagonal_psd_gershgorin(self):
        cert = certificate(self.m, 2, paired=True)
        for i in range(8):
            off = sum(abs(cert.WtW[i][j]) for j in range(8) if j != i)
            self.assertGreaterEqual(cert.e[i] - cert.WtW[i][i], off)

    def test_identical_models_bound_zero(self):
        ident = [self.m[0], self.m[0]]
        bound = certificate(ident, 2, paired=True).box_min()
        self.assertLess(abs(float(bound)), 1e-9)
        self.assertEqual(lead(ident, [Fr(1), Fr(2)] * 4), 0)

    def test_paired_beats_separate_typically(self):
        rng = random.Random(11)
        wins = 0
        for _ in range(15):
            m = gen_pair(rng, 10, 3, 0.72, 0.68)
            if lead(m, [Fr(1)] * 10) <= 0:
                m = [m[1], m[0]]
            if (certificate(m, 2, True).box_min()
                    > certificate(m, 2, False).box_min()):
                wins += 1
        self.assertGreaterEqual(wins, 13)

    def test_profile_at_A_equals_box_min(self):
        cert = certificate(self.m, 2, paired=True)
        self.assertEqual(cert.profile(2, 2), cert.box_min())

    def test_profile_c0_equals_D(self):
        # anchor m*1 with y = 0: c0 = P(m*1) = F(m*1) = D by homogeneity
        cert = certificate(self.m, 2, paired=True)
        c0, _, _ = cert.profile_coeffs(2)
        self.assertEqual(c0, lead(self.m, [Fr(1)] * 8))

    def test_profile_lower_bounds_B(self):
        cert = certificate(self.m, 2, paired=True)
        lb, ub, _, _ = B_enclosure(self.m, Fr(3, 2), eps=2e-4)
        self.assertLessEqual(float(cert.profile(2, Fr(3, 2))), float(ub))

    def test_certified_factor_bracket(self):
        m = gen_pair(random.Random(1), 8, 3, 0.80, 0.60)
        cert = certificate(m, 2, paired=True)
        lo, hi = cert.certified_factor_bracket(2)
        self.assertGreater(lo, 1)
        if hi is not None:
            self.assertLess(lo, hi)
            self.assertGreater(cert.profile(2, lo), 0)


class TestRetuning(unittest.TestCase):
    def setUp(self):
        self.m = gen_pair(random.Random(13), 6, 3, 0.72, 0.68)
        if lead(self.m, [Fr(1)] * 6) <= 0:
            self.m = [self.m[1], self.m[0]]
        self.cert = certificate(self.m, 2, paired=True)

    def test_H_min_equals_best_translation(self):
        lam = Fr(3, 2)
        for s in (Fr(1), Fr(5, 4)):
            val, y = self.cert.H_min(s, lam)
            self.assertEqual(self.cert.P_y_box_min(y, s, lam), val)
            self.assertEqual(self.cert.retuning_gap(y, s, lam), 0)

    def test_gap_formula(self):
        lam, s = Fr(3, 2), Fr(1)
        y = [Fr(0)] * 6  # z = 0 is in Z_1 since v = 3/2 * 1
        gap = self.cert.retuning_gap(y, s, lam)
        self.assertEqual(gap, self.cert.H(s, lam, y)
                         - self.cert.P_y_box_min(y, s, lam))
        self.assertGreaterEqual(gap, 0)

    def test_ceiling_above_profile_below_B(self):
        lam = Fr(3, 2)
        T = Fr(100, 3) * max(self.cert.H_min(Fr(s, 4), lam)[0]
                             for s in (4, 5))
        self.assertGreaterEqual(T, self.cert.profile(2, lam))
        _, ub, _, _ = B_enclosure(self.m, lam, eps=2e-4)
        self.assertLessEqual(float(T), float(ub) + 1e-9)


class TestSearchAndGroups(unittest.TestCase):
    def setUp(self):
        self.m = gen_pair(random.Random(5), 8, 3, 0.72, 0.68)

    def test_vertex_min_is_feasible_upper(self):
        val, w = vertex_min(self.m, 2)
        self.assertEqual(val, lead(self.m, w))
        lb, ub, _, _ = B_enclosure(self.m, 2, eps=2e-4)
        self.assertLessEqual(lb, float(ub))
        self.assertLessEqual(float(ub), float(val) + 1e-9)

    def test_gradient_search_not_better_than_vertex(self):
        self.assertGreaterEqual(gradient_sign_search(self.m, 2)[0],
                                vertex_min(self.m, 2)[0])

    def test_group_aggregation_preserves_equal_weights(self):
        groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
        agg = aggregate_groups(self.m, groups)
        self.assertEqual(lead(agg, [Fr(1)] * 2),
                         lead(self.m, [Fr(1)] * 8))
        # group-only minimum is >= unrestricted vertex minimum
        self.assertGreaterEqual(vertex_min(agg, 2)[0],
                                vertex_min(self.m, 2)[0])

    def test_fixed_share_vertices_feasible(self):
        groups = [[0, 1, 2], [3, 4, 5], [6, 7]]
        for w in fixed_share_vertices(8, groups, 2):
            means = [sum(w[i] for i in g) / len(g) for g in groups]
            self.assertTrue(all(x == means[0] for x in means))
            self.assertTrue(all(1 <= x <= 2 for x in w))

    def test_fixed_share_min_above_unrestricted(self):
        groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
        self.assertGreaterEqual(
            fixed_share_vertex_min(self.m, groups, 2)[0],
            vertex_min(self.m, 2)[0])

    def test_classify_consistent(self):
        status, bound, wit = classify(self.m, 2)
        if status == "protected":
            self.assertGreater(bound, 0)
        elif status == "reversed":
            self.assertLessEqual(wit, 0)
        else:
            self.assertLessEqual(bound, 0)
            self.assertGreater(wit, 0)

    def test_bootstrap_runs(self):
        val = bootstrap_percentile(self.m, draws=200, seed=1)
        self.assertIsInstance(val, float)

    def test_panel_pairs(self):
        panel = gen_panel(random.Random(2), 6, 2, [0.8, 0.7, 0.6])
        self.assertGreater(lead([panel[0], panel[2]], [Fr(1)] * 6), 0)


if __name__ == "__main__":
    unittest.main()
