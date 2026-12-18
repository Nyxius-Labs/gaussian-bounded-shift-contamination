import sys
sys.path.insert(0, ".")
import numpy as np
from math import log
from bounds import params, thm2_new, thm2_old, parametric, upper_at, prop15, kmax
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
al = 0.25; P = params(al); phi0 = P["phi0"]
say("alpha = 0.25: largest eps (on a grid of 20000 points) up to which the bound holds for all smaller grid eps")
for r in [1, 5, 10, 50]:
    grid = np.geomspace(1e-5, 0.5, 20000)
    lb_ok = []
    ub_ok = []
    for eps in grid:
        v = thm2_new(al, r, eps)
        lb_ok.append(v is not None and v > parametric(eps))
        try:
            T, e1 = upper_at(al, r, eps)
            ub_ok.append(T["new"] < 4*phi0**2/eps**2)
        except AssertionError:
            ub_ok.append(False)
    def thresh(ok):
        i = 0
        while i < len(ok) and ok[i]: i += 1
        return grid[i-1] if i > 0 else None
    say("r=%g: lower bound above parametric for eps up to %.4g; upper bound below 4 phi0^2/eps^2 for eps up to %.4g" % (r, thresh(lb_ok), thresh(ub_ok)))
eps = 0.1; r = 1
T, e1 = upper_at(al, r, eps)
say("(0.25,1,0.1): Thm2 new %.2f old %.2f, parametric %.2f, Thm3 new at gap eps-2gamma %.2f (old %.2f), 4phi0^2/eps^2 %.2f, Prop 15 explicit %.2f" % (thm2_new(al, r, eps), thm2_old(al, r, eps), parametric(eps), T["new"], T["old"], 4*phi0**2/eps**2, prop15(al, eps)))
for eps in [1e-2, 1e-4, 1e-12]:
    T, e1 = upper_at(al, 1, eps)
    say("r=1 eps=%g: ratio of explicit exponents new %.4f old %.4f" % (eps, T["new"]/thm2_new(al, 1, eps), T["old"]/thm2_old(al, 1, eps)))
open(sys.argv[1], "w").write("\n".join(out) + "\n")
