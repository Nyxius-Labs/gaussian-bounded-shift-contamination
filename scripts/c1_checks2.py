import sys
sys.path.insert(0, ".")
from bounds import *
import numpy as np, math
from math import log, e
from scipy.optimize import brentq
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)
say("== D_old - D_new on cells where the old hypotheses of Theorem 3 hold")
cnt = 0; bad = 0; mind = 1e9; arg = None
for al in [0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.45, 0.49]:
    for eps in np.geomspace(1e-6, 0.5, 40):
        for r in np.geomspace(eps*0.5, 1/eps, 60):
            if not radius_ok(al, r, eps): continue
            T = thm3(al, r, eps)
            if not T["old_hyp"]: continue
            cnt += 1
            d = T["old"] - T["new"]
            if d < mind: mind = d; arg = (al, eps, r, T["o0"])
            if d <= 0: bad += 1
say("cells:", cnt, "violations:", bad, "min difference:", round(mind, 4), "at (alpha, eps, r, o0) =", arg)
say("== difference formula constant")
c = 1 - log(4*math.pi) + log(1.28) + 0.14
say("1 - ln(4 pi) + ln 1.28 + 0.14 =", c, " 4 - ln 16 =", 4 - log(16))
say("== saturation constant g(s) = 2 s ln(8/(e s)) - 17 s^2/32")
g = lambda s: 2*s*log(8/(e*s)) - 17*s*s/32
gp = lambda s: 2*log(8/s) - 4 - 17*s/16
s_star = brentq(gp, 0.1, 0.9)
say("s* =", s_star, "g(s*) =", g(s_star), " old 4/e^2 =", 4/e**2)
say("== check on the explicit Theorem 2 at r = s* phi0/eps (alpha = 0.25)")
P = params(0.25)
for eps in [1e-2, 1e-3, 1e-4, 1e-5]:
    r = s_star*P["phi0"]/eps
    v = thm2_new(0.25, r, eps)
    say(eps, "LB eps^2/phi0^2 =", v*eps**2/P["phi0"]**2 if v else None)
open(sys.argv[1], "w").write("\n".join(out) + "\n")
