import numpy as np, sys
from scipy.optimize import linprog
from numpy.polynomial import chebyshev as C
from numpy.polynomial.hermite_e import hermegauss
z, w = hermegauss(90); w = w/w.sum()
def sm(y, K, h, d):
    out = np.zeros((K+1, len(y)))
    for zi, wi in zip(z, w):
        out += wi*C.chebvander((y+np.sqrt(d)*zi)/h, K).T
    return out[1:]
def block(c, alpha, y, K, h, ds):
    return np.hstack([(1-alpha)*sm(np.array([c]), K, h, d)[:, :1] + alpha*sm(y, K, h, d) for d in ds])
def resid(alpha, eps, h, d0, ds1, K, N=301):
    y = np.linspace(-h, h, N)
    B0 = block(-eps/2, alpha, y, K, h, [d0]); B1 = block(eps/2, alpha, y, K, h, ds1)
    M = np.hstack([B0, -B1]); n0, n1 = B0.shape[1], B1.shape[1]; nv = n0+n1+1
    A = np.vstack([np.hstack([M, -np.ones((K,1))]), np.hstack([-M, -np.ones((K,1))])])
    Aeq = np.zeros((2, nv)); Aeq[0,:n0] = 1; Aeq[1,n0:n0+n1] = 1
    c = np.zeros(nv); c[-1] = 1
    r = linprog(c, A_ub=A, b_ub=np.zeros(2*K), A_eq=Aeq, b_eq=[1,1], bounds=[(0,None)]*nv, method='highs')
    return r.fun if r.status == 0 else np.nan
alpha, h, eps = 0.25, 1.0, float(sys.argv[1])
print("eps", eps, "kappa", np.arcsin(alpha/(1-alpha))/np.arcsin(eps/(2*h)), flush=True)
for D in [1e-3, 1e-2, 3e-2, 1e-1, 3e-1]:
    for d0 in [0, D/2, D]:
        ds1 = np.linspace(0, D, 7); Km = 0
        for K in range(1, 60):
            t = resid(alpha, eps, h, d0, ds1, K)
            if not (t <= 1e-8): break
            Km = K
        print(f"D {D:7.1e} d0 {d0:7.1e}  K {Km}  resid(K+1) {t:.2e}", flush=True)
