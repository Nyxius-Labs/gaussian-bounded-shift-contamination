import sys
sys.path.insert(0, ".")
from strict_lp_lib import lam_strict, kdeg
from math import asin, sin, cos, pi
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
say("== (ii) o = 3 mod 4 with a cos(pi/o) <= b: LP value equals sin(o theta)")
errs = []
for (r, eps) in [(1, 0.1), (1, 0.05), (2, 0.1), (1, 0.2), (1, 0.02), (0.5, 0.1), (3, 0.1)]:
    a = r + eps/2; b = r - eps/2
    for o in [3, 7, 11, 15, 19, 23]:
        th = asin(eps/(2*a))
        if o*th > pi/2 or a*cos(pi/o) > b: continue
        errs.append(abs(lam_strict(o, eps, r, N=3000) - sin(o*th)))
say("cells:", len(errs), "max |LP - sin(o theta)|: %.2e" % max(errs))
say("== strict degree by LP (tie tolerance 1e-6) against the refined proposition")
cells = 0; inset = 0; mod0 = 0; det = 0; det_ok = 0; undet = 0; plus2 = 0; viol = []
for al in [0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.45]:
    u = al/(1-al); phi0 = asin(u)
    for ratio in [1.2, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]:
        eps = 0.1; r = ratio*eps; a = r + eps/2; b = r - eps/2
        kap = phi0/asin(eps/(2*a)); kapp = phi0/asin(eps/(2*b))
        kmax = kdeg(kap); kp = kdeg(kapp)
        o = 1; os_ = None
        while o <= kap + 6:
            if lam_strict(o, eps, r, N=3000) <= u + 1e-6:
                os_ = o; o += 2
            else:
                break
        ks = 0 if os_ is None else os_ + 1
        cells += 1
        if kp <= ks <= min(kp + 2, kmax): inset += 1
        else: viol.append(("set", al, ratio, kmax, kp, ks))
        if kp % 4 == 0:
            mod0 += 1
            if ks != kp: viol.append(("mod4", al, ratio, kmax, kp, ks))
        else:
            o2 = kp + 1
            if a*cos(pi/o2) <= b:
                det += 1
                pred = kp + 2 if o2 <= kap else kp
                if pred == ks: det_ok += 1
                else: viol.append(("ii", al, ratio, kmax, kp, ks, pred))
            else:
                undet += 1
        if ks == kp + 2: plus2 += 1
say("cells:", cells, "in [k', min(k'+2, kmax)]:", inset, "k'=0 mod 4:", mod0,
    "k'=2 mod 4 decided by (ii):", det, "agree:", det_ok, "undecided:", undet, "k_strict = k'+2:", plus2)
say("violations:", viol)
open(sys.argv[1], "w").write("\n".join(out) + "\n")
