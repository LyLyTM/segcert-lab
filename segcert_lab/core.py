"""Exact simulation of *Certifying Segmentation Performance Gains Under
Benchmark Reweighting* (arXiv:2612.28719).

Setup (Section 3.1 of the paper).  Two models j in {0, 1}, K classes,
n weighted units.  For model j and class k, t[j][k] and u[j][k] are the
per-unit intersection / union pixel counts.  With shared positive weights w

    R_jk(w) = (t_jk . w) / (u_jk . w),
    F(w)    = (100/K) * sum_k (R_0k(w) - R_1k(w))      [percentage points]
    D       = F(1),        B_Lambda = min_{w in [1, Lambda]^n} F(w).

What is exact here (Fraction throughout):

* F, its gradient at equal weights, the unit scores p_i = D + n g_i and
  the first-order ("Linear") score / threshold of eq. (5);
* the share range of a subset under a cap and its maximal change;
* Proposition 2's two-image construction, including the exact table of
  D, Lambda_lin, Lambda*_+ and Lambda*_- for h = 18 and h = 14;
* the paired quadratic lower bound of Section 4.2: the exact expansion
  (10), the product ceilings, rational row scales (c = (3/2)^e makes
  every square row rational), a Gershgorin diagonal E with
  E - W^T W >= 0, and Lemma 1's separable minorant P of the form (6),
  for both the paired rows and the "separate" (unpaired) rows;
* Theorem 1's simultaneous profile Q_A(rho) = c0 - c1 rho - c2 rho^2,
  the centred-vs-anchored comparison, and rational brackets for the
  certified factor from eq. (8) by sign bisection (no rounded roots);
* Theorem 2's retuning ceiling T(s) = min H_s over the displacement
  box, computed exactly by active-set enumeration (H_s is convex), the
  identity min_z P_{y*}(z) = min H_s at y* = argmin H_s, and the exact
  gap formula max_z grad H_s(y).(y - z) for a general translation;
* group-only weights by exact aggregation of counts, and vertices of
  the fixed-group-shares polytope.

What is numeric (labelled as such wherever used): the global minimum
B_Lambda is enclosed by branch-and-bound whose node bound is the paired
quadratic bound refitted at the box centre in float; the upper end is
always an exactly evaluated feasible weight vector, and the lower end
is the float bound minus a safety margin.  Bootstrap percentiles are
float Monte Carlo.
"""

import heapq
import itertools
import math
import random
from fractions import Fraction

Fr = Fraction


# ----------------------------------------------------------------------
# The pooled lead F(w), gradient, Linear screen (Section 3)
# ----------------------------------------------------------------------

def n_units(models):
    return len(models[0][0][0])


def n_classes(models):
    return len(models[0])


def lead(models, w):
    """F(w) exactly, w a sequence of Fractions (or ints)."""
    K = n_classes(models)
    s = Fr(0)
    for k in range(K):
        for j, sgn in ((0, 1), (1, -1)):
            t, u = models[j][k]
            s += sgn * Fr(sum(t[i] * w[i] for i in range(len(w))),
                          sum(u[i] * w[i] for i in range(len(w))))
    return Fr(100, K) * s


def lead_f(models, w):
    K = n_classes(models)
    n = len(w)
    s = 0.0
    for k in range(K):
        for j, sgn in ((0, 1), (1, -1)):
            t, u = models[j][k]
            s += sgn * (sum(t[i] * w[i] for i in range(n)) /
                        sum(u[i] * w[i] for i in range(n)))
    return 100.0 / K * s


def gradient_at_ones(models):
    """Exact gradient g = grad F(1); sum_i g_i = 0."""
    n = n_units(models)
    K = n_classes(models)
    g = [Fr(0)] * n
    for k in range(K):
        for j, sgn in ((0, 1), (1, -1)):
            t, u = models[j][k]
            U = sum(u)
            T = sum(t)
            R = Fr(T, U)
            for i in range(n):
                g[i] += sgn * Fr(100, K) * (t[i] - R * u[i]) / U
    return g


def unit_scores(models):
    """p_i = D + n g_i of eq. (5)."""
    n = n_units(models)
    D = lead(models, [Fr(1)] * n)
    g = gradient_at_ones(models)
    return [D + n * g[i] for i in range(n)]


def linear_lead(models, w):
    """F_lin(w) = sum w_i p_i / sum w_i, exact."""
    p = unit_scores(models)
    return sum(Fr(w[i]) * p[i] for i in range(len(w))) / sum(Fr(x) for x in w)


def linear_threshold(models, tau=Fr(0)):
    """Lambda_lin(tau) of eq. (5); None represents infinity."""
    n = n_units(models)
    D = lead(models, [Fr(1)] * n)
    p = unit_scores(models)
    denom = sum(max(Fr(0), tau - p[i]) for i in range(n))
    if denom == 0:
        return None
    return 1 + n * (D - tau) / denom


def share_range(p, lam):
    """Exact range of a subset share p under cap lam (Section 3.1)."""
    p = Fr(p)
    lam = Fr(lam)
    return p / (p + lam * (1 - p)), lam * p / (lam * p + 1 - p)


def max_share_change(lam):
    """(sqrt(lam)-1)/(sqrt(lam)+1), float."""
    s = math.sqrt(float(lam))
    return (s - 1) / (s + 1)


# ----------------------------------------------------------------------
# Proposition 2: identical gradients, different reversal thresholds
# ----------------------------------------------------------------------

def confusion_counts(C):
    """Confusion matrix (rows true, cols predicted) -> per-class (t, u)
    for a single unit: t_k = C[k][k], u_k = row_k + col_k - C[k][k]."""
    K = len(C)
    out = []
    for k in range(K):
        row = sum(C[k])
        col = sum(C[r][k] for r in range(K))
        out.append((C[k][k], row + col - C[k][k]))
    return out


def prop2_models(sign, h):
    """The two comparisons of Proposition 2.  sign = +1 or -1, h in
    {18, 14}.  Returns models[j][k] = (t list over 2 units, u list)."""
    s = sign

    def C(x, y, z):
        # entries can be half-integers in the paper's parametrisation;
        # for the values used they are integers.
        m = [[x, 20 - Fr(x, 2), 20 - Fr(x, 2)],
             [y, z, 40 - y - z],
             [y, 40 - y - z, z]]
        assert all(v.denominator == 1 for row in m for v in row)
        return [[int(v) for v in row] for row in m]

    # comparison +: image s has C(20+14s, 10+9s, 20-4s);
    # comparison -: image s has C(20+2s, 10-9s, 20+2s), s = +/-1.
    if s == 1:
        m0 = [C(20 + 14 * t, 10 + 9 * t, 20 - 4 * t) for t in (1, -1)]
    else:
        m0 = [C(20 + 2 * t, 10 - 9 * t, 20 + 2 * t) for t in (1, -1)]
    m1 = [C(h, 20 - Fr(h, 2), 20)] * 2
    models = []
    for mats in (m0, m1):
        per_unit = [confusion_counts(Cm) for Cm in mats]
        models.append([([per_unit[0][k][0], per_unit[1][k][0]],
                        [per_unit[0][k][1], per_unit[1][k][1]])
                       for k in range(3)])
    return models


def prop2_thresholds(sign, h, tau=Fr(0)):
    """Exact (D, Lambda_lin, Lambda*) for Proposition 2; Lambda* is
    None when no finite cap reverses the lead.  Derived from
    F(eta) = (100/3)(1/3 - h/(80-h) + 8 eta/(60 + 18 s eta)) with
    eta = (w_+ - w_-)/(w_+ + w_-) in [-rho, rho]."""
    models = prop2_models(sign, h)
    D = lead(models, [Fr(1), Fr(1)])
    lam_lin = linear_threshold(models, tau)
    delta = 3 * (D - tau) / 100
    rho = 60 * delta / (8 + 18 * sign * delta)
    lam_star = None if rho >= 1 else (1 + rho) / (1 - rho)
    return D, lam_lin, lam_star


# ----------------------------------------------------------------------
# Paired / separate quadratic certificate (Section 4.2, Lemma 1)
# ----------------------------------------------------------------------

def _rows(models, v, lo, paired):
    """Product rows (h, l, G) with subtracted terms gamma(w) (h.z)(l.z),
    gamma <= G on w >= lo, plus a_sum and f = (K/100) F(v).  Exact."""
    n = len(v)
    K = n_classes(models)
    rows = []
    a_sum = [Fr(0)] * n
    for k in range(K):
        xs, betas = [], []
        for j in range(2):
            t, u = models[j][k]
            U = sum(u[i] * v[i] for i in range(n))
            T = sum(t[i] * v[i] for i in range(n))
            R = T / U
            xs.append([(t[i] - R * u[i]) / U for i in range(n)])
            betas.append([Fr(u[i]) / U for i in range(n)])
        a = [xs[0][i] - xs[1][i] for i in range(n)]
        for i in range(n):
            a_sum[i] += a[i]
        sb = [sum(betas[j][i] * lo[i] for i in range(n)) for j in range(2)]
        if paired:
            rows.append((a, betas[1], 1 / sb[1]))
            rows.append((xs[0], [betas[0][i] - betas[1][i] for i in range(n)],
                         1 / (sb[0] * sb[1])))
        else:
            rows.append((xs[0], betas[0], 1 / sb[0]))
            rows.append(([-x for x in xs[1]], betas[1], 1 / sb[1]))
    f = Fr(K, 100) * lead(models, v)
    return rows, a_sum, f


def _square_rows(rows, n, e_range=range(-45, 46)):
    """Rational square rows W: row = c (t h + l) with t = G/(4 c^2),
    c = (3/2)^e chosen per row by a float proxy for the bound loss."""
    W = []
    for h, l, G in rows:
        hf = [float(x) for x in h]
        lf = [float(x) for x in l]
        Gf = float(G)
        best = None
        for e in e_range:
            cf = 1.5 ** e
            tf = Gf / (4 * cf * cf)
            loss = sum(abs(cf * (tf * hf[i] + lf[i])) for i in range(n))
            if best is None or loss < best[0]:
                best = (loss, e)
        c = Fr(3, 2) ** best[1]
        t = G / (4 * c * c)
        W.append([c * (t * h[i] + l[i]) for i in range(n)])
    return W


def _gershgorin_diagonal(W, n):
    """e_i = (W^T W)_ii + sum_{j != i} |(W^T W)_ij|; then
    E - W^T W is diagonally dominant with nonnegative diagonal, hence
    positive semidefinite.  Exact."""
    WtW = [[sum(W[r][i] * W[r][j] for r in range(len(W)))
            for j in range(n)] for i in range(n)]
    e = [WtW[i][i] + sum(abs(WtW[i][j]) for j in range(n) if j != i)
         for i in range(n)]
    return e, WtW


class Certificate:
    """Separable quadratic minorant P(w) = c + b.w - sum d_i w_i^2 <= F(w)
    on the box [lo, hi]^n (form (6)), with all construction data kept
    for Theorem 1 / Theorem 2 reuse.  All quantities exact Fractions;
    units are percentage points except q/H_s which use (K/100) F units
    as in the paper."""

    def __init__(self, models, lo, hi, paired=True, anchor=None, y=None):
        self.models = models
        self.n = n_units(models)
        self.K = n_classes(models)
        self.lo = [Fr(x) for x in lo]
        self.hi = [Fr(x) for x in hi]
        self.paired = paired
        self.v = ([Fr(x) for x in anchor] if anchor is not None
                  else [(self.lo[i] + self.hi[i]) / 2 for i in range(self.n)])
        rows, self.a_sum, self.f = _rows(models, self.v, self.lo, paired)
        self.rows = rows
        self.W = _square_rows(rows, self.n)
        self.e, self.WtW = _gershgorin_diagonal(self.W, self.n)
        self.y = [Fr(0)] * self.n if y is None else [Fr(x) for x in y]
        self._build_P()

    def _build_P(self):
        # (K/100) F(w) >= f + ||W y||^2 + (a - 2 W^T W y).z
        #                 - sum_i e_i (z_i - y_i)^2,   z = w - v   (12)
        n, K = self.n, self.K
        Wy = [sum(self.W[r][i] * self.y[i] for i in range(n))
              for r in range(len(self.W))]
        const = self.f + sum(x * x for x in Wy)
        lin = [self.a_sum[i]
               - 2 * sum(self.WtW[i][j] * self.y[j] for j in range(n))
               for i in range(n)]
        # expand in w: const + lin.(w-v) - sum e_i (w_i - v_i - y_i)^2
        scale = Fr(100, K)
        c = const - sum(lin[i] * self.v[i] for i in range(n)) \
            - sum(self.e[i] * (self.v[i] + self.y[i]) ** 2 for i in range(n))
        self.c = scale * c
        self.b = [scale * (lin[i] + 2 * self.e[i] * (self.v[i] + self.y[i]))
                  for i in range(n)]
        self.d = [scale * self.e[i] for i in range(n)]

    def P(self, w):
        return self.c + sum(self.b[i] * w[i] - self.d[i] * w[i] * w[i]
                            for i in range(self.n))

    def box_min(self, lo=None, hi=None):
        """Exact min of the separable concave P over a box (endpoints)."""
        lo = self.lo if lo is None else [Fr(x) for x in lo]
        hi = self.hi if hi is None else [Fr(x) for x in hi]
        tot = self.c
        for i in range(self.n):
            tot += min(self.b[i] * x - self.d[i] * x * x
                       for x in (lo[i], hi[i]))
        return tot

    # Theorem 1 profile -------------------------------------------------
    def profile_coeffs(self, A):
        """c0, c1, c2 of eq. (7) for a bound checked on [1, A]^n."""
        A = Fr(A)
        m = (1 + A) / 2
        c0 = self.P([m] * self.n)
        c1 = m * sum(abs(self.b[i] - 2 * m * self.d[i])
                     for i in range(self.n))
        c2 = m * m * sum(self.d)
        return c0, c1, c2

    def profile(self, A, lam):
        """Q_A(rho) with rho = (lam-1)/(lam+1); exact."""
        c0, c1, c2 = self.profile_coeffs(A)
        rho = (Fr(lam) - 1) / (Fr(lam) + 1)
        return c0 - c1 * rho - c2 * rho * rho

    def certified_factor_bracket(self, A, tau=Fr(0), steps=60):
        """Rational bracket (lo, hi) for the factor certified by the
        profile (eq. (8)) by sign bisection on Q_A(rho) - tau.
        Returns (1, 1) if even rho = 0 does not certify, and
        (A, None) if the whole range through A is certified."""
        A = Fr(A)
        c0, c1, c2 = self.profile_coeffs(A)
        if c0 <= tau:
            return Fr(1), Fr(1)
        rho_A = (A - 1) / (A + 1)

        def Q(rho):
            return c0 - c1 * rho - c2 * rho * rho

        if Q(rho_A) > tau:
            return A, None
        lo, hi = Fr(0), rho_A
        for _ in range(steps):
            mid = (lo + hi) / 2
            if Q(mid) > tau:
                lo = mid
            else:
                hi = mid
        return (1 + lo) / (1 - lo), (1 + hi) / (1 - hi)

    # Theorem 2 retuning ceiling ---------------------------------------
    def q(self, z):
        """q(z) = f + a.z - ||W z||^2 in (K/100) F units."""
        Wz = [sum(self.W[r][i] * z[i] for i in range(self.n))
              for r in range(len(self.W))]
        return (self.f + sum(self.a_sum[i] * z[i] for i in range(self.n))
                - sum(x * x for x in Wz))

    def H(self, s, lam, z):
        """H_s(z) of Theorem 2 for cap lam at scale s ((K/100) units)."""
        s = Fr(s)
        lam = Fr(lam)
        tot = self.q(z)
        for i in range(self.n):
            l = s - self.v[i]
            u = s * lam - self.v[i]
            tot += self.e[i] * (z[i] - l) * (z[i] - u)
        return tot

    def H_min(self, s, lam):
        """Exact (min H_s, argmin) over Z_s by active-set enumeration.
        H_s is convex (Hessian 2(E - W^T W) >= 0), so the KKT point is
        the global minimum; n <= 9 recommended (3^n systems)."""
        s = Fr(s)
        lam = Fr(lam)
        n = self.n
        l = [s - self.v[i] for i in range(n)]
        u = [s * lam - self.v[i] for i in range(n)]
        # grad H(z) = a - 2 W^T W z + 2 e_i z_i - e_i (l_i + u_i)
        M = [[2 * ((self.e[i] if i == j else Fr(0)) - self.WtW[i][j])
              for j in range(n)] for i in range(n)]
        rhs0 = [self.e[i] * (l[i] + u[i]) - self.a_sum[i] for i in range(n)]
        best = None
        for state in itertools.product((-1, 0, 1), repeat=n):
            z = [None] * n
            free = []
            for i, st in enumerate(state):
                if st == -1:
                    z[i] = l[i]
                elif st == 1:
                    z[i] = u[i]
                else:
                    free.append(i)
            if free:
                A = [[M[i][j] for j in free] for i in free]
                rhs = [rhs0[i] - sum(M[i][j] * z[j] for j in range(n)
                                     if z[j] is not None) for i in free]
                sol = _solve(A, rhs)
                if sol is None:
                    continue
                for idx, i in enumerate(free):
                    z[i] = sol[idx]
            if any(z[i] < l[i] or z[i] > u[i] for i in range(n)):
                continue
            grad = [sum(M[i][j] * z[j] for j in range(n)) - rhs0[i]
                    for i in range(n)]
            ok = True
            for i, st in enumerate(state):
                if st == -1 and grad[i] < 0:
                    ok = False
                if st == 1 and grad[i] > 0:
                    ok = False
                if st == 0 and grad[i] != 0:
                    ok = False
            if not ok:
                continue
            val = self.H(s, lam, z)
            if best is None or val < best[0]:
                best = (val, list(z))
        return best

    def P_y_box_min(self, y, s, lam):
        """Exact min over Z_s of the translated separable bound P_y
        ((K/100) units), separable so endpoints per coordinate."""
        s = Fr(s)
        lam = Fr(lam)
        n = self.n
        Wy = [sum(self.W[r][i] * y[i] for i in range(n))
              for r in range(len(self.W))]
        const = self.f + sum(x * x for x in Wy)
        lin = [self.a_sum[i]
               - 2 * sum(self.WtW[i][j] * y[j] for j in range(n))
               for i in range(n)]
        tot = const
        for i in range(n):
            l = s - self.v[i]
            u = s * lam - self.v[i]
            tot += min(lin[i] * z - self.e[i] * (z - y[i]) ** 2
                       for z in (l, u))
        return tot

    def retuning_gap(self, y, s, lam):
        """H_s(y) - min_z P_y(z) = max_z grad H_s(y).(y - z), exact,
        for y in Z_s (Theorem 2 discussion)."""
        s = Fr(s)
        lam = Fr(lam)
        n = self.n
        # grad H_s(y) = a - 2 W^T W y + e_i (2 y_i - l_i - u_i)
        grad = []
        for i in range(n):
            l = s - self.v[i]
            u = s * lam - self.v[i]
            grad.append(self.a_sum[i]
                        - 2 * sum(self.WtW[i][j] * y[j] for j in range(n))
                        + self.e[i] * (2 * y[i] - l - u))
        tot = Fr(0)
        for i in range(n):
            l = s - self.v[i]
            u = s * lam - self.v[i]
            tot += max(grad[i] * (y[i] - l), grad[i] * (y[i] - u))
        return tot


def _solve_f(A, rhs):
    """Float Gaussian elimination with partial pivoting; None if
    (near-)singular.  Screening only -- exact results use _solve."""
    m = len(A)
    M = [list(A[i]) + [rhs[i]] for i in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(m):
            if r != col and M[r][col] != 0:
                factor = M[r][col] / M[col][col]
                M[r] = [M[r][c] - factor * M[col][c] for c in range(m + 1)]
    return [M[i][m] / M[i][i] for i in range(m)]


def _solve(A, rhs):
    """Exact Gaussian elimination; None if singular."""
    m = len(A)
    M = [list(A[i]) + [rhs[i]] for i in range(m)]
    for col in range(m):
        piv = next((r for r in range(col, m) if M[r][col] != 0), None)
        if piv is None:
            return None
        M[col], M[piv] = M[piv], M[col]
        for r in range(m):
            if r != col and M[r][col] != 0:
                factor = M[r][col] / M[col][col]
                M[r] = [M[r][c] - factor * M[col][c] for c in range(m + 1)]
    return [M[i][m] / M[i][i] for i in range(m)]


def certificate(models, lam=2, paired=True, anchor=None, y=None):
    n = n_units(models)
    return Certificate(models, [Fr(1)] * n, [Fr(lam)] * n,
                       paired=paired, anchor=anchor, y=y)


# ----------------------------------------------------------------------
# Witness search: vertices, the paper's gradient-sign search (4.4)
# ----------------------------------------------------------------------

def vertex_min(models, lam=2):
    """Exact min of F over the 2^n vertices of [1, lam]^n, with witness.
    Float screening first (margin 1e-6 points, far above float error);
    every surviving vertex is evaluated exactly."""
    n = n_units(models)
    scored = []
    for bits in itertools.product((0, 1), repeat=n):
        wf = [float(lam) if b else 1.0 for b in bits]
        scored.append((lead_f(models, wf), bits))
    cutoff = min(s for s, _ in scored) + 1e-6
    best = None
    for s, bits in scored:
        if s > cutoff:
            continue
        w = [Fr(lam) if b else Fr(1) for b in bits]
        val = lead(models, w)
        if best is None or val < best[0]:
            best = (val, w)
    return best


def gradient_sign_search(models, lam=2, steps=12):
    """Section 4.4 Search: repeatedly put weight lam on coordinates with
    negative derivative of F at the current point, 1 elsewhere; retain
    the smallest lead seen.  Exact evaluations; float derivatives."""
    n = n_units(models)
    K = n_classes(models)

    def grad_f(w):
        g = [0.0] * n
        for k in range(K):
            for j, sgn in ((0, 1), (1, -1)):
                t, u = models[j][k]
                U = sum(u[i] * w[i] for i in range(n))
                T = sum(t[i] * w[i] for i in range(n))
                R = T / U
                for i in range(n):
                    g[i] += sgn * 100.0 / K * (t[i] - R * u[i]) / U
        return g

    w = [1.0] * n
    best = (lead(models, [Fr(1)] * n), [Fr(1)] * n)
    seen = set()
    for _ in range(steps):
        g = grad_f(w)
        w = [float(lam) if g[i] < 0 else 1.0 for i in range(n)]
        key = tuple(w)
        if key in seen:
            break
        seen.add(key)
        wex = [Fr(lam) if x == float(lam) else Fr(1) for x in w]
        val = lead(models, wex)
        if val < best[0]:
            best = (val, wex)
    return best


# ----------------------------------------------------------------------
# Branch-and-bound enclosure of B_Lambda (numeric lower end)
# ----------------------------------------------------------------------

def _paired_bound_f(models, lo, hi):
    """Float paired-quadratic bound refitted at the box centre."""
    n = len(lo)
    K = n_classes(models)
    v = [(lo[i] + hi[i]) / 2 for i in range(n)]
    rows = []
    a_sum = [0.0] * n
    for k in range(K):
        xs, betas = [], []
        for j in range(2):
            t, u = models[j][k]
            U = sum(u[i] * v[i] for i in range(n))
            T = sum(t[i] * v[i] for i in range(n))
            R = T / U
            xs.append([(t[i] - R * u[i]) / U for i in range(n)])
            betas.append([u[i] / U for i in range(n)])
        a = [xs[0][i] - xs[1][i] for i in range(n)]
        for i in range(n):
            a_sum[i] += a[i]
        sb = [sum(betas[j][i] * lo[i] for i in range(n)) for j in range(2)]
        rows.append((a, betas[1], 1.0 / sb[1]))
        rows.append((xs[0], [betas[0][i] - betas[1][i] for i in range(n)],
                     1.0 / (sb[0] * sb[1])))
    W = []
    for h, l, G in rows:
        best = None
        for e in range(-40, 41):
            c = 2.0 ** (e / 2)
            t = G / (4 * c * c)
            loss = sum(abs(c * (t * h[i] + l[i])) * (hi[i] - lo[i]) / 2
                       for i in range(n))
            if best is None or loss < best[0]:
                best = (loss, [c * (t * h[i] + l[i]) for i in range(n)])
        W.append(best[1])
    tot = K / 100.0 * lead_f(models, v)
    for i in range(n):
        ei = 0.0
        for j in range(n):
            wij = sum(W[r][i] * W[r][j] for r in range(len(W)))
            ei += abs(wij) if j != i else wij
        zlo, zhi = lo[i] - v[i], hi[i] - v[i]
        tot += min(a_sum[i] * z - ei * z * z for z in (zlo, zhi))
    return 100.0 / K * tot


def B_enclosure(models, lam=2, eps=5e-4, max_nodes=20000, constraint=None):
    """Enclose B_lam = min F over [1, lam]^n (optionally under a
    fixed-group-shares constraint given as a list of groups).

    Returns (lower_float, upper_exact_Fraction, witness, nodes).
    The upper end is F at an exactly evaluated feasible vertex/centre;
    the lower end is the float branch-and-bound bound minus 1e-9.
    """
    n = n_units(models)
    lo0 = [1.0] * n
    hi0 = [float(lam)] * n

    def feasible_box(lo, hi):
        if constraint is None:
            return True
        # group means must share a common value
        a = max(sum(lo[i] for i in g) / len(g) for g in constraint)
        b = min(sum(hi[i] for i in g) / len(g) for g in constraint)
        return a <= b + 1e-12

    # upper bound: vertices (exact), filtered by the constraint
    if constraint is None:
        best_val, best_w = vertex_min(models, lam)
    else:
        best_val, best_w = None, None
        for w in fixed_share_vertices(n, constraint, lam):
            val = lead(models, w)
            if best_val is None or val < best_val:
                best_val, best_w = val, w
    best_f = float(best_val)

    heap = [(_paired_bound_f(models, lo0, hi0), 0, lo0, hi0)]
    nodes = 0
    lb = heap[0][0]
    while heap and nodes < max_nodes:
        lb, _, lo, hi = heapq.heappop(heap)
        nodes += 1
        if best_f - lb <= eps:
            break
        i = max(range(n), key=lambda i: hi[i] - lo[i])
        if hi[i] - lo[i] <= 0:
            continue
        mid = (lo[i] + hi[i]) / 2
        for a, b in ((lo[i], mid), (mid, hi[i])):
            lo2, hi2 = list(lo), list(hi)
            lo2[i], hi2[i] = a, b
            if not feasible_box(lo2, hi2):
                continue
            bd = _paired_bound_f(models, lo2, hi2)
            if bd < best_f:
                if constraint is None:
                    c = [(lo2[j] + hi2[j]) / 2 for j in range(n)]
                    cf = lead_f(models, c)
                    if cf < best_f:
                        wex = [Fr(x).limit_denominator(2 ** 20) for x in c]
                        val = lead(models, wex)
                        if val < best_val:
                            best_val, best_w = val, wex
                            best_f = float(val)
                heapq.heappush(heap, (bd, nodes, lo2, hi2))
    return lb - 1e-9, best_val, best_w, nodes


# ----------------------------------------------------------------------
# Group restrictions (Section 6.2)
# ----------------------------------------------------------------------

def aggregate_groups(models, groups):
    """Group-only weights: replace each count vector by group sums."""
    out = []
    for j in range(2):
        mj = []
        for k in range(n_classes(models)):
            t, u = models[j][k]
            mj.append(([sum(t[i] for i in g) for g in groups],
                       [sum(u[i] for i in g) for g in groups]))
        out.append(mj)
    return out


def fixed_share_vertices(n, groups, lam=2):
    """Vertices of {w in [1, lam]^n : all group means equal}, exact.
    A vertex has at most rank = len(groups)-1 coordinates off bounds;
    enumerate the free set and bound assignments, solve exactly."""
    G = len(groups)
    # equality rows: mean_g - mean_0 = 0 for g = 1..G-1
    rows = []
    for g in range(1, G):
        row = [Fr(0)] * n
        for i in groups[g]:
            row[i] += Fr(1, len(groups[g]))
        for i in groups[0]:
            row[i] -= Fr(1, len(groups[0]))
        rows.append(row)
    rank = G - 1
    rows_f = [[float(x) for x in row] for row in rows]
    verts = []
    seen = set()
    for free in itertools.combinations(range(n), rank):
        fixed = [i for i in range(n) if i not in free]
        for bits in itertools.product((0, 1), repeat=len(fixed)):
            # float screening: solve the small system in float first,
            # exact-solve only candidates feasible within a margin
            wf = [None] * n
            for idx, i in enumerate(fixed):
                wf[i] = float(lam) if bits[idx] else 1.0
            if rank:
                Af = [[rows_f[r][i] for i in free] for r in range(rank)]
                rhsf = [-sum(rows_f[r][i] * wf[i] for i in fixed)
                        for r in range(rank)]
                solf = _solve_f(Af, rhsf)
                if solf is None:
                    continue
                if any(x < 1 - 1e-9 or x > float(lam) + 1e-9
                       for x in solf):
                    continue
            w = [None] * n
            for idx, i in enumerate(fixed):
                w[i] = Fr(lam) if bits[idx] else Fr(1)
            A = [[rows[r][i] for i in free] for r in range(rank)]
            rhs = [-sum(rows[r][i] * w[i] for i in fixed)
                   for r in range(rank)]
            sol = _solve(A, rhs) if rank else []
            if sol is None:
                continue
            for idx, i in enumerate(free):
                w[i] = sol[idx]
            if any(w[i] < 1 or w[i] > lam for i in range(n)):
                continue
            key = tuple(w)
            if key not in seen:
                seen.add(key)
                verts.append(w)
    return verts


def fixed_share_vertex_min(models, groups, lam=2):
    best = None
    for w in fixed_share_vertices(n_units(models), groups, lam):
        val = lead(models, w)
        if best is None or val < best[0]:
            best = (val, w)
    return best


# ----------------------------------------------------------------------
# Synthetic panels
# ----------------------------------------------------------------------

def gen_pair(rng, n, K, skill0, skill1, noise=0.18, fp_rate=0.35):
    """Two models' counts on n units, K classes.  Truth pixels per
    unit/class; TP rate ~ skill + noise, FP proportional to truth."""
    truth = [[rng.randint(20, 120) for _ in range(n)] for _ in range(K)]
    models = []
    for skill in (skill0, skill1):
        mk = []
        for k in range(K):
            t, u = [], []
            for i in range(n):
                base = truth[k][i]
                rate = max(0.05, min(0.98, skill + rng.gauss(0, noise)))
                tp = int(base * rate)
                fp = int(base * rng.uniform(0.02, fp_rate) * (1.2 - skill))
                t.append(tp)
                u.append(base + fp)
            mk.append((t, u))
        models.append(mk)
    return models


def gen_panel(rng, n, K, skills, noise=0.18):
    """Counts for len(skills) models sharing the same truth; returns a
    list of per-model class counts, so a pair (a, b) is
    [panel[a], panel[b]]."""
    truth = [[rng.randint(20, 120) for _ in range(n)] for _ in range(K)]
    panel = []
    for skill in skills:
        mk = []
        for k in range(K):
            t, u = [], []
            for i in range(n):
                base = truth[k][i]
                rate = max(0.05, min(0.98, skill + rng.gauss(0, noise)))
                tp = int(base * rate)
                fp = int(base * rng.uniform(0.02, 0.35) * (1.2 - skill))
                t.append(tp)
                u.append(base + fp)
            mk.append((t, u))
        panel.append(mk)
    return panel


def bootstrap_percentile(models, draws=2000, q=0.025, seed=0):
    """Paired bootstrap percentile of the lead (float Monte Carlo)."""
    rng = random.Random(seed)
    n = n_units(models)
    K = n_classes(models)
    vals = []
    for _ in range(draws):
        idx = [rng.randrange(n) for _ in range(n)]
        s = 0.0
        ok = True
        for k in range(K):
            for j, sgn in ((0, 1), (1, -1)):
                t, u = models[j][k]
                U = sum(u[i] for i in idx)
                if U == 0:
                    ok = False
                    break
                s += sgn * sum(t[i] for i in idx) / U
            if not ok:
                break
        if ok:
            vals.append(100.0 / K * s)
    vals.sort()
    return vals[min(len(vals) - 1, int(q * len(vals)))]


def classify(models, lam=2, tau=Fr(0)):
    """Paper's three-way decision at a cap: 'protected' if the paired
    certificate proves F > tau on the whole box, 'reversed' if a
    feasible vertex witness has F <= tau, else 'open'.  Returns
    (status, certificate_bound, witness_value)."""
    cert = certificate(models, lam, paired=True)
    bound = cert.box_min()
    wit, _ = vertex_min(models, lam)
    if bound > tau:
        return "protected", bound, wit
    if wit <= tau:
        return "reversed", bound, wit
    return "open", bound, wit
