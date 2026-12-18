import sys
sys.path.insert(0, ".")
import numpy as np
from math import sqrt, log
from scipy.optimize import minimize
from bounds import gamma_of, thm3, radius_ok
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

def meb_radius(X):
    c0 = X.mean(0)
    f = lambda c: np.max(np.linalg.norm(X - c, axis=1))
    best = None
    for start in [c0] + [X[i] for i in range(min(5, len(X)))]:
        res = minimize(f, start, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000, maxfev=40000))
        if best is None or res.fun < best: best = res.fun
    return best

say("== Jung: minimal enclosing ball radius <= diam * sqrt(d/(2(d+1)))")
rng = np.random.default_rng(3)
worst = 0.0
for d in [2, 3, 5]:
    for t in range(150):
        k = rng.integers(d+1, 3*d+4)
        X = rng.normal(size=(k, d))
        if t % 10 == 0:
            V = np.eye(d+1)[:, :]; V = V - V.mean(0); U, S, Wt = np.linalg.svd(V); X = V @ Wt[:d].T
        D = max(np.linalg.norm(X[i]-X[j]) for i in range(len(X)) for j in range(i))
        R = meb_radius(X)
        worst = max(worst, R/(D*sqrt(d/(2*(d+1)))))
say("max R / (diam sqrt(d/(2(d+1)))) over 450 sets (simplices included):", round(worst, 6))

say("== exponent factor of the d-dimensional tournament against the 1-d bound (alpha=0.25, r=1)")
def gap_for(eps, d, al=0.25, r=1.0):
    c = sqrt(d/(2*(d+1)))
    lo, hi = 1e-6*eps, eps
    for _ in range(200):
        mid = 0.5*(lo+hi)
        g = gamma_of(al, r, mid)
        if (mid + g)*c + g/2 < eps/2: lo = mid
        else: hi = mid
    return lo
for d in [1, 2, 3, 10, 100]:
    row = []
    for eps in [1e-3, 1e-6, 1e-9]:
        g = gamma_of(0.25, 1.0, eps); e1d = eps - 2*g
        e1 = gap_for(eps, d)
        row.append(thm3(0.25, 1.0, e1)["new"]/thm3(0.25, 1.0, e1d)["new"])
    say("d=%d: ratio of exponents %.4f %.4f %.4f ; sqrt(2d/(d+1)) = %.4f ; old net factor 2/(1-rho) at rho=1/2: 4" % (d, row[0], row[1], row[2], sqrt(2*d/(d+1))))
open(sys.argv[1], "w").write("\n".join(out) + "\n")
