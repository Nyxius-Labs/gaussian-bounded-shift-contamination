import numpy as np, sys
from scipy.optimize import linprog
from numpy.polynomial import chebyshev as C
from numpy.polynomial.hermite_e import hermegauss

def smeared_cheb(y, K, h, delta, nq=80):
    z, w = hermegauss(nq); w = w/w.sum()
    out = np.zeros((K+1, len(y)))
    for zi, wi in zip(z, w):
        x = np.clip((y + np.sqrt(delta)*zi)/h, -50, 50)
        out += wi*C.chebvander(x, K).T
    return out

def resid(alpha, eps, h, delta, K, N=801):
    y = np.linspace(-h, h, N)
    A0 = C.chebvander(y/h, K).T[1:]
    A1 = smeared_cheb(y, K, h, delta)[1:]
    a0 = C.chebvander(np.array([-eps/2])/h, K).T[1:, 0]
    a1 = smeared_cheb(np.array([eps/2]), K, h, delta)[1:, 0]
    b = (1-alpha)*(a1 - a0)
    nv = 2*N + 1
    c = np.zeros(nv); c[-1] = 1
    M = np.hstack([alpha*A0, -alpha*A1])
    Aub = np.vstack([np.hstack([M, -np.ones((K,1))]), np.hstack([-M, -np.ones((K,1))])])
    bub = np.concatenate([b, -b])
    Aeq = np.zeros((2, nv)); Aeq[0,:N] = 1; Aeq[1,N:2*N] = 1
    r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=[1,1], bounds=[(0,None)]*nv, method='highs')
    return r.fun

alpha, eps, h = 0.25, float(sys.argv[1]) if len(sys.argv)>1 else 0.05, 1.0
phi0 = np.arcsin(alpha/(1-alpha)); kappa = phi0/np.arcsin(eps/(2*h))
print("eps", eps, "kappa", kappa)
for delta in [0, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]:
    Kmax = 0
    for K in range(1, 80):
        t = resid(alpha, eps, h, delta, K)
        if t > 1e-8: break
        Kmax = K
    print(f"delta {delta:8.1e}  K(delta) {Kmax}  resid at K+1 {t:.2e}", flush=True)
