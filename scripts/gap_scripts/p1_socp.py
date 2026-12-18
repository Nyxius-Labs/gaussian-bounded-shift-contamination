import numpy as np, sys, math
from scipy.optimize import minimize
from numpy.polynomial import chebyshev as C
from numpy.polynomial.hermite_e import hermegauss
z, w = hermegauss(60); w = w/w.sum()
def heat_vals(y, K, h, d):
    out = np.zeros((len(y), K+1))
    s = np.sqrt(complex(d))
    for zi, wi in zip(z, w):
        out += wi*np.real(C.chebvander((y + s*zi)/h, K))
    return out
def var_mats(ts, K, h, s_noise, s_herm):
    # E f(t + sqrt(s_noise) Z)^2 with f = exp(-s_herm D^2/2) P  -> rows of f values at nodes
    mats = []
    for t in ts:
        F = heat_vals(t + np.sqrt(s_noise)*z, K, h, -s_herm)
        mats.append(F.T @ (w[:, None]*F))
    return mats
def solve(alpha, eps, h, delta, K, Ny=121, Nt=41):
    y = np.linspace(-h, h, Ny); ts = np.linspace(-h, h, Nt)
    A0y = heat_vals(y, K, h, 0.0); a0 = heat_vals(np.array([-eps/2]), K, h, 0.0)[0]
    A1y = heat_vals(y, K, h, delta); a1 = heat_vals(np.array([eps/2]), K, h, delta)[0]
    L0 = -((1-alpha)*a0[None, :] + alpha*A0y)   # >= 1
    L1 = (1-alpha)*a1[None, :] + alpha*A1y      # >= 1
    Lin = np.vstack([L0, L1])
    Q = var_mats(ts, K, h, 1.0, 1.0) + var_mats(ts, K, h, 1.0+delta, 1.0)
    # start: LP-free init via least squares on the witness sign pattern
    from scipy.optimize import linprog
    nv = K+1
    r = linprog(np.zeros(nv), A_ub=-Lin, b_ub=-np.ones(len(Lin)), bounds=[(None, None)]*nv, method='highs')
    if r.status != 0: return np.inf
    c0 = r.x
    scale = max(float(c0 @ M @ c0) for M in Q)
    Qs = [M/scale for M in Q]
    x0 = np.concatenate([c0, [1.0]])
    cons = [{'type': 'ineq', 'fun': lambda x: Lin @ x[:-1] - 1, 'jac': lambda x: np.hstack([Lin, np.zeros((len(Lin), 1))])},
            {'type': 'ineq', 'fun': lambda x: np.array([x[-1] - x[:-1] @ M @ x[:-1] for M in Qs]),
             'jac': lambda x: np.array([np.concatenate([-2*M @ x[:-1], [1.0]]) for M in Qs])}]
    res = minimize(lambda x: x[-1], x0, jac=lambda x: np.concatenate([np.zeros(nv), [1.0]]), constraints=cons, method='SLSQP', options={'maxiter': 500, 'ftol': 1e-12})
    x = res.x
    ok = np.all(Lin @ x[:-1] >= 1 - 1e-6)
    V = max(float(x[:-1] @ M @ x[:-1]) for M in Q)
    return math.log(V) if ok else np.inf
alpha, h, eps = 0.25, 1.0, float(sys.argv[1])
phi0 = math.asin(alpha/(1-alpha)); kap = phi0/math.asin(eps/(2*h)); o = int(kap) if int(kap) % 2 else int(kap)-1
print("eps", eps, "kappa", kap, "k_max", o+1, flush=True)
for dl in [0, eps**4, -eps**4, eps**3, -eps**3, eps**2, -eps**2, 4*eps**2, -4*eps**2, 16*eps**2]:
    row = [solve(alpha, eps, h, dl, K) for K in range(o+2, o+8)]
    print(f"delta {dl:+.2e}  ln V by K={o+2}..{o+7}: " + " ".join(f"{v:8.2f}" for v in row) + f"   min {min(row):.2f}", flush=True)
