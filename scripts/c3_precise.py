import sys
sys.path.insert(0, ".")
import mpmath as mp
from math import cos, pi
from strict_lp_lib import lam_strict
from c3_exact_formula import lam_formula
out = []
cases = [(1, 0.1, 11), (1, 0.1, 15), (1, 0.1, 19), (1, 0.05, 11), (1, 0.05, 15), (1, 0.05, 19),
         (1, 0.2, 7), (1, 0.2, 11), (1, 0.02, 19), (2, 0.1, 11), (2, 0.1, 15), (2, 0.1, 19)]
worst = 0
for (r, eps, o) in cases:
    a = r + eps/2; b = r - eps/2
    assert a*cos(pi/o) > b
    lp = lam_strict(o, eps, r, N=12000)
    f, info = lam_formula(a, b, o, eps/2)
    d = abs(lp - float(f)); worst = max(worst, d)
    out.append("r=%g eps=%g o=%d LP=%.9f formula=%.9f diff=%.2e" % (r, eps, o, lp, float(f), d))
out.append("max diff over 12 two-interval cells: %.2e" % worst)
print("\n".join(out)); open(sys.argv[1], "w").write("\n".join(out) + "\n")
