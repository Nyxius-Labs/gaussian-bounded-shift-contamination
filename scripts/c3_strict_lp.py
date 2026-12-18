import sys
import numpy as np
from math import asin, pi, floor, sin, cos
from scipy.optimize import linprog

out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

def lam_strict(o, eps, r, N=6000):
    """max P(eps/2) over odd P, deg<=o, |P|<=1 on [0,b], P>=-1 on [b,a]; a=r+eps/2, b=r-eps/2.
    P in odd Chebyshev basis T_j(y/a)."""
    a = r + eps/2; b = r - eps/2
    js = np.arange(1, o+1, 2)
    xs_b = b*(1 - np.cos(np.linspace(0, pi/2, N)))
    xs_b = np.unique(np.concatenate([xs_b, b*np.sin(np.linspace(0, pi/2, N))]))
    xs_ab = np.linspace(b, a, N)
    def T(y):
        t = np.arccos(np.clip(y/a, -1, 1))
        return np.cos(np.outer(t, js))
    A_ub = np.vstack([T(xs_b), -T(xs_b), -T(xs_ab)])
    b_ub = np.ones(A_ub.shape[0])
    c = -T(np.array([eps/2]))[0]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)]*len(js), method="highs")
    assert res.status == 0, res.message
    return -res.fun

def lam_window(o, eps, h):
    th = asin(eps/(2*h))
    return sin(o*th) if o*th <= pi/2 else 1.0

def lo(x):
    if x < 1: return None
    o = floor(x)
    return o if o % 2 else o-1

def kdeg(kap):
    o = lo(kap)
    return 0 if o is None else o+1

say("== A. o = 1 mod 4: strict value equals sin(o theta') (window b = r - eps/2)")
rows = []
for (al, r, eps) in [(0.25, 1, 0.1), (0.1, 1, 0.05), (0.4, 0.5, 0.1), (0.25, 2, 0.1), (0.3, 1, 0.2)]:
    a = r + eps/2; b = r - eps/2
    for o in [1, 5, 9, 13, 17, 21]:
        thb = asin(eps/(2*b))
        if o*thb > pi/2: continue
        L = lam_strict(o, eps, r)
        rows.append(abs(L - sin(o*thb)))
say("max |LP - sin(o theta')| over cells:", "%.2e" % max(rows), "cells:", len(rows))

say("== B. o = 3 mod 4: strict value against sin(o theta) (window a) and sin(o theta') (window b)")
for (al, r, eps) in [(0.25, 1, 0.1), (0.1, 1, 0.05), (0.25, 2, 0.1), (0.3, 1, 0.2), (0.25, 1, 0.02)]:
    a = r + eps/2; b = r - eps/2
    for o in [3, 7, 11, 15, 19]:
        tha = asin(eps/(2*a)); thb = asin(eps/(2*b)); thr = asin(eps/(2*r))
        if o*thb > pi/2: continue
        L = lam_strict(o, eps, r)
        say("  (r,eps,o)=(%g,%g,%d): window a %.6f  strict %.6f  window r %.6f  window b %.6f" % (r, eps, o, sin(o*tha), L, sin(o*thr), sin(o*thb)))

say("== C. strict degree by LP against k' and the refined proposition")
cells = 0; ok_set = 0; ok_mod = 0; plus2 = 0; viol = []
for al in [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.45]:
    u = al/(1-al); phi0 = asin(u)
    for ratio in [1.2, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]:
        eps = 0.1; r = ratio*eps
        a = r + eps/2; b = r - eps/2
        kap = phi0/asin(eps/(2*a)); kapp = phi0/asin(eps/(2*b))
        kmax = kdeg(kap); kp = kdeg(kapp)
        o = 1; os_ = None
        while True:
            if o*asin(eps/(2*b)) > pi/2 + 1e-12 and o > kap + 2: break
            L = lam_strict(o, eps, r)
            if L <= u + 1e-9:
                os_ = o; o += 2
            else:
                break
            if o > kap + 6: break
        ks = 0 if os_ is None else os_+1
        cells += 1
        if ks in (kp, kp+2) and kmax-4 <= ks <= kmax: ok_set += 1
        else: viol.append((al, ratio, kmax, kp, ks))
        if kp % 4 == 0 and ks != kp: viol.append(("mod4", al, ratio, kmax, kp, ks))
        elif kp % 4 == 0: ok_mod += 1
        if ks == kp + 2: plus2 += 1
say("cells:", cells, "k_strict in {k', k'+2} and in [kmax-4, kmax]:", ok_set, "k'=0 mod 4 with k_strict=k':", ok_mod, "cells with k_strict = k'+2:", plus2)
say("violations:", viol)
open(sys.argv[1], "w").write("\n".join(out) + "\n")
