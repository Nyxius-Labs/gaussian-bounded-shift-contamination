import sys
sys.path.insert(0, ".")
import mpmath as mp
from math import asin, sin, cos, pi
from strict_lp_lib import lam_strict, kdeg
from c3_exact_formula import eq_measure_parts, bisect
mp.mp.dps = 25
out = []
def say(*x):
    s = " ".join(str(v) for v in x); print(s, flush=True); out.append(s)

def x_value(a, b, o, s):
    """returns x_o = (o pi/2) mu_E([0, s^2]) for the set E of the exact proposition"""
    if o % 4 == 1:
        return o*asin(min(1.0, s/b)) if s <= b else float("inf")
    if a*cos(pi/o) <= b*(1 + 1e-12):
        return o*asin(s/a)
    beta, delta = mp.mpf(b)**2, mp.mpf(a)**2
    f = lambda c: eq_measure_parts(beta, c*c, delta)[2] - mp.mpf(2)/o
    lo, hi = mp.mpf(b)*(1 + mp.mpf(10)**-9), mp.mpf(a)*(1 - mp.mpf(10)**-9)
    assert f(lo) > 0 > f(hi), 'root not bracketed'
    c = bisect(f, lo, hi)
    mu_left = eq_measure_parts(beta, c*c, delta)[3]
    return float(o*mp.pi/2*mu_left(mp.mpf(s)**2))

say("== monotonicity of c -> mu_{E_c}([c^2, a^2]) (a=1.05, b=0.95)")
beta, delta = mp.mpf(0.95)**2, mp.mpf(1.05)**2
vals = [eq_measure_parts(beta, c*c, delta)[2] for c in [mp.mpf(0.95) + k*mp.mpf(0.1)/41 for k in range(1, 41)]]
say("strictly decreasing on 40 grid points:", all(vals[i] > vals[i+1] for i in range(len(vals)-1)), "range", mp.nstr(vals[0], 5), mp.nstr(vals[-1], 5))

say("== exact criterion against LP strict degree, 77 cells")
cells = 0; agree = 0; bad = []
for al in [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.45]:
    u = al/(1-al); phi0 = asin(u)
    for ratio in [1.2, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]:
        eps = 0.1; r = ratio*eps; a = r + eps/2; b = r - eps/2
        kap = phi0/asin(eps/(2*a)); kapp = phi0/asin(eps/(2*b))
        kp = kdeg(kapp)
        o = 1; os_ = None
        while o <= kap + 6:
            if lam_strict(o, eps, r, N=3000) <= u + 1e-6:
                os_ = o; o += 2
            else:
                break
        ks = 0 if os_ is None else os_ + 1
        if kp % 4 == 2:
            xo = x_value(a, b, kp + 1, eps/2)
            pred = kp + 2 if xo <= phi0 + 1e-9 else kp
        else:
            pred = kp
        cells += 1
        if pred == ks: agree += 1
        else: bad.append((al, ratio, kp, ks, pred))
        if kp % 4 == 2: say('  k\'=2 mod 4 cell', al, ratio, 'k\'=', kp, 'LP', ks, 'pred', pred, 'boundary/elementary' if a*cos(pi/(kp+1)) <= b*(1+1e-12) else 'two-interval')
say("cells:", cells, "exact prediction agrees:", agree, "disagreements:", bad)
open(sys.argv[1], "w").write("\n".join(out) + "\n")
