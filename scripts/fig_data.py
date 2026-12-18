import sys
sys.path.insert(0, ".")
import numpy as np
from math import log, pi, e, asin, floor
from bounds import params, thm2_new, thm2_old, parametric, upper_at, least_radius, kprime, psi, kmax
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
al = 0.25; eps = 0.01; P = params(al); phi0 = P["phi0"]
r1 = least_radius(al, eps); r2 = phi0/(2*pi*eps)
say("r1 %.6f r2 %.4f" % (r1, r2))
# blue: running max of max(parametric, Thm2 new) over r' <= r
rs = np.geomspace(0.002, 100, 160)
best = parametric(eps); blue = []
fine = np.geomspace(0.002, 100, 4000)
fi = 0
for r in rs:
    while fi < len(fine) and fine[fi] <= r:
        v = thm2_new(al, fine[fi], eps)
        if v is not None: best = max(best, v)
        fi += 1
    blue.append((r, best*eps**2))
say("BLUE " + " ".join("(%.5g,%.5g)" % p for p in blue))
# vermillion: Thm3 new display at gap eps-2gamma on [r1, r2], constant left of r1
T1, _ = upper_at(al, r1, eps)
verm = [(0.002, T1["new"]*eps**2), (r1, T1["new"]*eps**2)]
for r in np.geomspace(r1, r2, 80)[1:]:
    T, _ = upper_at(al, r, eps)
    verm.append((r, T["new"]*eps**2))
say("VERM " + " ".join("(%.5g,%.5g)" % p for p in verm))
say("4phi0^2 = %.5f ; peak of blue = %.5f at r about %.3g (s* phi0/eps = %.3f)" % (4*phi0**2, max(b for _, b in blue), [r for r, b in blue if b == max(bb for _, bb in blue)][0], 0.7333*phi0/eps))
# all radii table: 20 pairs, 60 radii on [r1, r2]
mins = 1e9; maxs = 0; viol = 0
for a_ in [0.05, 0.1, 0.25, 0.4, 0.45]:
    for ep in [1e-2, 1e-3, 1e-4, 1e-6]:
        R1 = least_radius(a_, ep); R2 = params(a_)["phi0"]/(2*pi*ep)
        for r in np.geomspace(R1, R2, 60):
            lo = parametric(ep); v = thm2_new(a_, r, ep)
            if v is not None: lo = max(lo, v)
            T, _ = upper_at(a_, r, ep); up = T["new"]
            mins = min(mins, lo/psi(r, ep)); maxs = max(maxs, up/psi(r, ep))
            if lo > up: viol += 1
say("ALLRADII lower/Psi >= %.4f upper/Psi <= %.3f violations %d" % (mins, maxs, viol))
# ratio figure: alpha = 0.25, r = 11.4
r = 11.4
pts_lb = []; pts_ub = []
for kt in np.geomspace(1000, 5.6234e8, 24):
    target = kt + 0.7
    # eps with kappa' = target: kappa' = phi0/asin(eps/(2r-eps))
    x = np.sin(phi0/target); ep = 2*r*x/(1 + x)
    k, kap = kprime(al, r, ep)
    lb = thm2_new(al, r, ep)
    T, _ = upper_at(al, r, ep); ub = T["new"]
    main = k*log(4*k/(e*r*r))
    pts_lb.append((k, lb/main)); pts_ub.append((k, ub/main))
say("RLB " + " ".join("(%.5g,%.4f)" % p for p in pts_lb))
say("RUB " + " ".join("(%.5g,%.4f)" % p for p in pts_ub))
open(sys.argv[1], "w").write("\n".join(out) + "\n")
