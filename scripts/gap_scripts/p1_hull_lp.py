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
def resid(alpha, eps, h, D, K, N=301, nd=5):
    y = np.linspace(-h, h, N); ds = np.linspace(0, D, nd)
    cols = []
    for c in (-eps/2, eps/2):
        blk = []
        for d in ds:
            at = sm(np.array([c]), K, h, d)[:, 0]
            blk.append((1-alpha)*at[:, None] + alpha*sm(y, K, h, d))
        cols.append(np.hstack(blk))
    M = np.hstack([cols[0], -cols[1]]); n0 = cols[0].shape[1]; nv = 2*n0 + 1
    A = np.vstack([np.hstack([M, -np.ones((K,1))]), np.hstack([-M, -np.ones((K,1))])])
    Aeq = np.zeros((2, nv)); Aeq[0,:n0] = 1; Aeq[1,n0:2*n0] = 1
    c = np.zeros(nv); c[-1] = 1
    r = linprog(c, A_ub=A, b_ub=np.zeros(2*K), A_eq=Aeq, b_eq=[1,1], bounds=[(0,None)]*nv, method='highs')
    return r.fun
alpha, h = 0.25, 1.0
eps = float(sys.argv[1])
phi0 = np.arcsin(alpha/(1-alpha)); print("eps", eps, "kappa", phi0/np.arcsin(eps/(2*h)), flush=True)
for D in [0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]:
    Km = 0
    for K in range(1, 60):
        t = resid(alpha, eps, h, D, K)
        if t > 1e-8: break
        Km = K
    print(f"D {D:8.1e}  K {Km}  resid(K+1) {t:.2e}", flush=True)
