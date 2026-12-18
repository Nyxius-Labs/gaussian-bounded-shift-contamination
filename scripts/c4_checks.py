import sys
sys.path.insert(0, ".")
import numpy as np
from math import log, sqrt, pi, e, ceil, floor, cos
from bounds import params, gamma_of, radius_ok, thm3, psi, kmax
from c2_checks import consts, eps_alpha

out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

def lnN_rho(al, eps, rho):
    P = params(al)
    g = gamma_of(al, rho, eps); e1 = eps - 2*g
    assert radius_ok(al, rho, e1)
    T = thm3(al, rho, e1)
    return T["new"] + log(1 + P["nmed"])

def lnN_inf(al, eps):
    P = params(al); phi0 = P["phi0"]; A = P["A"]
    ep = eps*(1-eps**2); kap = eps**2
    Om = 2*(phi0 + 3*kap)/ep
    b = 0.25*(1-al)*cos(phi0)*kap
    G = int(Om/(kap/(2*A))) + 1
    return log(4*log(24*G)) + Om*Om - 2*log(b) + 0.01 + log(1 + P["nmed"])

def ln_M(al, eps, r, K):
    rt1 = K["rho"]*eps
    if r <= rt1:
        rho = rt1
    else:
        j = ceil(log(r/rt1)/log(1 + eps) - 1e-12)
        rho = rt1*(1 + eps)**j
        if rho < r: rho *= (1 + eps)
    vals = [lnN_inf(al, eps)]
    try:
        vals.append(lnN_rho(al, eps, rho))
    except AssertionError:
        pass
    return min(vals), rho

say("== ln M_eps(r) / Psi_eps(r) against 1.1 C_alpha")
for al in [0.05, 0.1, 0.25, 0.4, 0.45]:
    K = consts(al)
    ea, _ = eps_alpha(al)
    worst = 0
    for eps in [ea, ea/10, ea/1000]:
        for r in np.geomspace(eps/100, 30/eps, 300):
            v, rho = ln_M(al, eps, r, K)
            worst = max(worst, v/psi(r, eps))
    say("alpha %.2f: max ln M/Psi = %.2f, 1.1 C_alpha = %.2f, ok=%s" % (al, worst, 1.1*K["C"], worst <= 1.1*K["C"]))

say("== fixed r = 1, alpha = 0.25: cost of not knowing r, and the two-term expansion")
al = 0.25; K = consts(al)
for eps in [1e-2, 1e-3, 1e-4, 1e-6, 1e-8]:
    v, rho = ln_M(al, eps, 1.0, K)
    known = lnN_rho(al, eps, 1.0)
    k, _ = kmax(al, 1.0, eps)
    main = k*log(4*k/e)
    say("eps %.0e: rho(r)=%.10f  ln M - ln N(known r) = %.2f  ln(1/eps) = %.1f  (ln M - k ln(4k/e))/sqrt(k) = %.3f" % (eps, rho, v - known, log(1/eps), (v - main)/sqrt(k)))
open(sys.argv[1], "w").write("\n".join(out) + "\n")
