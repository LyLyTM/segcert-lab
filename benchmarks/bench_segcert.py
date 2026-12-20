"""Benchmark / verification tables for segcert-lab (arXiv:2612.28719).

15 tables.  Exact arithmetic (Fraction) for F, gradients, the Linear
screen, Proposition 2, the paired/separate quadratic certificates,
Theorem 1 profiles and Theorem 2 retuning ceilings.  Labelled numeric:
branch-and-bound enclosures of B_Lambda (float node bounds, exact
witness upper end) and bootstrap percentiles (float Monte Carlo).
Synthetic panels are seeded; skills are TP-rate centres per model.
"""

import math
import random
import statistics
import sys
import time
from fractions import Fraction as Fr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from segcert_lab.core import (  # noqa: E402
    B_enclosure,
    Certificate,
    aggregate_groups,
    bootstrap_percentile,
    certificate,
    classify,
    fixed_share_vertex_min,
    gen_pair,
    gen_panel,
    gradient_at_ones,
    gradient_sign_search,
    lead,
    linear_threshold,
    max_share_change,
    prop2_models,
    prop2_thresholds,
    share_range,
    vertex_min,
)


def leader(m):
    n = len(m[0][0][0])
    return m if lead(m, [Fr(1)] * n) > 0 else [m[1], m[0]]


def main():
    t_start = time.time()

    print("== 1. Proposition 2 exact table (identical pooled counts and")
    print("      gradients, different reversal thresholds) ==")
    for h in (18, 14):
        for s in (1, -1):
            D, ll, ls = prop2_thresholds(s, h)
            print(f"  h={h} sign={s:+d} D={D} Lambda_lin={ll} "
                  f"Lambda*={ls if ls is not None else 'inf'}")
    print("  signs at cap 2, h=18: F_+(1,2)="
          f"{float(lead(prop2_models(1, 18), [Fr(1), Fr(2)])):.4f} "
          f"F_-(1,2)={float(lead(prop2_models(-1, 18), [Fr(1), Fr(2)])):.4f}")

    print("== 2. Subset share range under a cap (Section 3.1) ==")
    for lam in (Fr(5, 4), Fr(3, 2), Fr(2), Fr(5)):
        lo, hi = share_range(Fr(1, 4), lam)
        print(f"  Lambda={float(lam):.2f} p=1/4 -> [{float(lo):.4f}, "
              f"{float(hi):.4f}]  max|p'-p|={max_share_change(lam):.4f}")

    print("== 3. Paired vs separate certificate at cap 2 (exact bounds,")
    print("      30 pairs, n=10, K=3, skills 0.72/0.68) ==")
    rng = random.Random(11)
    gaps = []
    for _ in range(30):
        m = leader(gen_pair(rng, 10, 3, 0.72, 0.68))
        gaps.append(float(certificate(m, 2, True).box_min()
                          - certificate(m, 2, False).box_min()))
    print(f"  paired-separate: mean={statistics.mean(gaps):.3f} "
          f"median={statistics.median(gaps):.3f} min={min(gaps):.3f} "
          f"max={max(gaps):.3f} points; paired wins "
          f"{sum(g > 0 for g in gaps)}/30")

    print("== 4. Cancellation: identical unions / identical models ==")
    rng = random.Random(3)
    m = gen_pair(rng, 10, 3, 0.72, 0.68)
    same_u = [[(m[j][k][0], m[0][k][1]) for k in range(3)] for j in range(2)]
    print(f"  identical unions: D={float(lead(same_u, [Fr(1)]*10)):.3f} "
          f"paired={float(certificate(same_u, 2, True).box_min()):.3f} "
          f"separate={float(certificate(same_u, 2, False).box_min()):.3f}")
    ident = [m[0], m[0]]
    print(f"  identical models: paired bound="
          f"{float(certificate(ident, 2, True).box_min()):.2e} (true B=0)")

    print("== 5. Certificate slack vs true B_2 (B&B enclosure, n=8) ==")
    rng = random.Random(2)
    sl, vd, sg = [], [], []
    for _ in range(12):
        m = leader(gen_pair(rng, 8, 3, 0.72, 0.68))
        lb, ub, _, nodes = B_enclosure(m, 2, eps=2e-4)
        sl.append(float(ub) - float(certificate(m, 2, True).box_min()))
        vm = float(vertex_min(m, 2)[0])
        vd.append(vm - float(ub))
        sg.append(float(gradient_sign_search(m, 2)[0]) - vm)
    print(f"  slack B_2-cert: mean={statistics.mean(sl):.3f} "
          f"max={max(sl):.3f}; vertex-B_2: mean={statistics.mean(vd):.4f} "
          f"max={max(vd):.4f}; gradient-search-vertex max={max(sg):.4f}")

    print("== 6. Three-way decision at cap 2, close skills 0.705/0.695")
    print("      (40 pairs, tau=0 and tau=1/4 point) ==")
    for tau in (Fr(0), Fr(1, 4)):
        rng = random.Random(11)
        cls = {"protected": 0, "reversed": 0, "open": 0}
        for _ in range(40):
            m = leader(gen_pair(rng, 10, 3, 0.705, 0.695))
            cls[classify(m, 2, tau)[0]] += 1
        print(f"  tau={float(tau):.2f}: {cls}")

    print("== 7. Open claims resolved by B&B (does the truth reverse?) ==")
    rng = random.Random(11)
    opened = truly = 0
    for _ in range(40):
        m = leader(gen_pair(rng, 10, 3, 0.705, 0.695))
        if classify(m, 2)[0] == "open":
            opened += 1
            _, ub, _, _ = B_enclosure(m, 2, eps=2e-3)
            truly += ub <= 0
    print(f"  open={opened}/40, of which B_2<=0 by enclosure: {truly}")

    print("== 8. Linear threshold vs true Lambda* bracket (n=8,")
    print("      witness above / certificate below) ==")
    rng = random.Random(6)
    errs = []
    for _ in range(16):
        m = leader(gen_pair(rng, 8, 3, 0.71, 0.69))
        ll = linear_threshold(m)
        lo, hi = 1.0, 3.0
        for _ in range(8):
            mid = (lo + hi) / 2
            lam = Fr(mid).limit_denominator(10000)
            if vertex_min(m, lam)[0] <= 0:
                hi = mid
            elif certificate(m, lam, True).box_min() > 0:
                lo = mid
            else:
                break
        if ll is not None and hi < 3:
            errs.append(float(ll) / ((lo + hi) / 2) - 1)
    print(f"  Lambda_lin/Lambda*_mid - 1: mean={statistics.mean(errs):+.3f} "
          f"min={min(errs):+.3f} max={max(errs):+.3f} over {len(errs)} pairs")

    print("== 9. Theorem 1 profile: c0, centring vs anchoring ==")
    rng = random.Random(11)
    cent, c0err = [], []
    for _ in range(20):
        m = leader(gen_pair(rng, 10, 3, 0.72, 0.68))
        cert = certificate(m, 2, True)
        c0, _, _ = cert.profile_coeffs(2)
        c0err.append(abs(float(c0 - lead(m, [Fr(1)] * 10))))
        cent.append(float(cert.profile(2, Fr(3, 2))
                          - cert.box_min([1] * 10, [Fr(3, 2)] * 10)))
    print(f"  max|c0-D|={max(c0err):.2e} (anchor m*1, y=0 gives c0=D);")
    print(f"  centred-anchored at Lambda=1.5: mean={statistics.mean(cent):+.3f} "
          f"min={min(cent):+.3f} max={max(cent):+.3f}")

    print("== 10. Certified factor from one fit vs refitting ==")
    rng = random.Random(17)
    ratios = []
    for _ in range(12):
        m = leader(gen_pair(rng, 8, 3, 0.74, 0.68))
        cert = certificate(m, 2, True)
        lo, hi = cert.certified_factor_bracket(2)
        # refit bracket: largest cap in grid whose fresh certificate > 0
        refit = 1.0
        for num in range(20, 61):
            lam = Fr(num, 20)
            if certificate(m, lam, True).box_min() > 0:
                refit = float(lam)
        ratios.append(float(lo) / refit)
    print(f"  profile-certified / refit-certified factor: "
          f"mean={statistics.mean(ratios):.3f} min={min(ratios):.3f}")

    print("== 11. Theorem 2 retuning ceiling at Lambda=1.5 from A=2 fit")
    print("       (n=6 exact H_min; profile <= ceiling <= B) ==")
    rng = random.Random(13)
    rows = []
    for _ in range(8):
        m = leader(gen_pair(rng, 6, 3, 0.72, 0.68))
        cert = certificate(m, 2, True)
        lam = Fr(3, 2)
        T = Fr(100, 3) * max(cert.H_min(Fr(s, 4), lam)[0] for s in (4, 5))
        _, ub, _, _ = B_enclosure(m, lam, eps=2e-4)
        rows.append((float(cert.profile(2, lam)), float(T),
                     float(certificate(m, lam, True).box_min()),
                     float(ub)))
    print("  means profile/ceiling/refit/B = "
          + "/".join(f"{statistics.mean(c):.3f}" for c in zip(*rows)))

    print("== 12. Translation y optimisation gain (exact coordinate")
    print("       ascent on the certificate, n=6) ==")
    rng = random.Random(21)
    gains = []
    for _ in range(6):
        m = leader(gen_pair(rng, 6, 3, 0.72, 0.68))
        y = [Fr(0)] * 6
        best = certificate(m, 2, True).box_min()
        for step in (Fr(1, 4), Fr(1, 16), Fr(1, 64)):
            improved = True
            while improved:
                improved = False
                for i in range(6):
                    for d in (-step, step):
                        y2 = list(y)
                        y2[i] += d
                        val = Certificate(m, [Fr(1)] * 6, [Fr(2)] * 6,
                                          True, y=y2).box_min()
                        if val > best:
                            best, y = val, y2
                            improved = True
        gains.append(float(best - certificate(m, 2, True).box_min()))
    print(f"  y-gain mean={statistics.mean(gains):.3f} "
          f"max={max(gains):.3f} points over y=0")

    print("== 13. Group restrictions on a 6-model panel (n=12, 3 groups;")
    print("       vertex witnesses at cap 2) ==")
    rng = random.Random(5)
    panel = gen_panel(rng, 12, 3, [0.78, 0.75, 0.72, 0.70, 0.67, 0.64])
    groups = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]]
    rev = rev_g = rev_f = tot = 0
    for a in range(6):
        for b in range(a + 1, 6):
            m = [panel[a], panel[b]]
            if lead(m, [Fr(1)] * 12) <= 0:
                continue
            tot += 1
            rev += vertex_min(m, 2)[0] <= 0
            rev_g += vertex_min(aggregate_groups(m, groups), 2)[0] <= 0
            rev_f += fixed_share_vertex_min(m, groups, 2)[0] <= 0
    print(f"  pairs={tot} reversed unrestricted={rev} group-only={rev_g} "
          f"fixed-shares={rev_f}")

    print("== 14. Bootstrap interval vs reversal; drop in SD units ==")
    rng = random.Random(4)
    pos = pos_rev = 0
    for trial in range(16):
        m = leader(gen_pair(rng, 12, 3, 0.72, 0.68))
        if bootstrap_percentile(m, draws=800, seed=trial) > 0:
            pos += 1
            pos_rev += vertex_min(m, 2)[0] <= 0
    print(f"  positive 95% interval: {pos}/16, of which reversed at "
          f"cap 2: {pos_rev}")
    for n in (6, 12, 24):
        rng = random.Random(8)
        drops = []
        for _ in range(10):
            m = leader(gen_pair(rng, n, 3, 0.72, 0.68))
            g = gradient_at_ones(m)
            sd = math.sqrt(sum(float(x) ** 2 for x in g))
            drop = float(lead(m, [Fr(1)] * n) - vertex_min(m, 2)[0]) \
                if n <= 12 else float(lead(m, [Fr(1)] * n)
                                      - gradient_sign_search(m, 2)[0])
            drops.append(drop / sd)
        print(f"  n={n}: (D - worst lead)/||g||_2 mean="
              f"{statistics.mean(drops):.2f}")

    print("== 15. Winner vs full order; cap sweep (panel + one pair) ==")
    rng = random.Random(5)
    panel = gen_panel(rng, 12, 3, [0.78, 0.75, 0.72, 0.70, 0.67, 0.64])
    order = sorted(range(6),
                   key=lambda a: -float(lead([panel[a], panel[0]],
                                              [Fr(1)] * 12)))
    adj, allp = [], []
    for x in range(6):
        for y in range(x + 1, 6):
            m = leader([panel[order[x]], panel[order[y]]])
            ll = linear_threshold(m)
            if ll is not None:
                allp.append(float(ll))
                if y == x + 1:
                    adj.append(float(ll))
    print(f"  Linear thresholds: min adjacent={min(adj):.3f} "
          f"min all pairs={min(allp):.3f} winner-vs-field min="
          f"{min(float(linear_threshold(leader([panel[order[0]], panel[order[y]]])) or 99) for y in range(1, 6)):.3f}")
    m = leader(gen_pair(random.Random(2), 8, 3, 0.72, 0.68))
    sweep = []
    for lam in (Fr(1), Fr(5, 4), Fr(3, 2), Fr(7, 4), Fr(2), Fr(3)):
        lb, ub, _, _ = B_enclosure(m, lam, eps=2e-3)
        sweep.append(f"{float(lam):.2f}:{float(ub):.3f}")
    print("  B_Lambda upper end sweep: " + " ".join(sweep))

    print(f"\ntotal {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
