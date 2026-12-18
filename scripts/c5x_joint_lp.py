import numpy as np
from numpy.polynomial import chebyshev as C
from scipy.optimize import linprog
from math import sqrt, pi, sin, asin

def basis(P, K):
    x, y = P[:, 0], P[:, 1]
    Tx = np.stack([C.chebval(x, np.eye(K + 1)[a]) for a in range(K + 1)])
    Ty = np.stack([C.chebval(y, np.eye(K + 1)[a]) for a in range(K + 1)])
    rows = [Tx[a] * Ty[b] for a in range(K + 1) for b in range(K + 1 - a) if a + b >= 1]
    return np.array(rows)

def disk_grid(nr, nb):
    pts = []
    for i in range(1, nr + 1):
        rad = np.sin(0.5 * pi * i / nr)
        m = max(6, int(nb * rad))
        t = 2 * pi * (np.arange(m) + 0.5 * (i % 2)) / m
        pts.append(np.c_[rad * np.cos(t), rad * np.sin(t)])
    pts.append(np.zeros((1, 2)))
    return np.vstack(pts)

def ustar(mus, K, grid):
    B = basis(grid, K)
    Bm = basis(np.asarray(mus), K)
    nb, N = B.shape
    k = len(mus)
    nv = k * N + 1
    Aeq, beq = [], []
    for j in range(1, k):
        A = np.zeros((nb, nv))
        A[:, j * N:(j + 1) * N] = B
        A[:, 0:N] -= B
        Aeq.append(A); beq.append(Bm[:, 0] - Bm[:, j])
    for j in range(k):
        a = np.zeros(nv); a[j * N:(j + 1) * N] = 1; a[-1] = -1
        Aeq.append(a[None]); beq.append(np.zeros(1))
    Aeq = np.vstack(Aeq); beq = np.concatenate(beq)
    c = np.zeros(nv); c[-1] = 1
    res = linprog(c, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * nv, method="highs")
    return res.fun if res.status == 0 else np.inf

if __name__ == "__main__":
    grid = disk_grid(14, 160)
    print("grid points", len(grid))
    for K in [5, 7, 9, 11, 13]:
        for rho in [0.05, 0.1, 0.15]:
            pair = [(-rho, 0.0), (rho, 0.0)]
            tri = [(rho * np.cos(2 * pi * i / 3), rho * np.sin(2 * pi * i / 3)) for i in range(3)]
            sd = rho * sqrt(3) / 2
            pair_side = [(-sd, 0.0), (sd, 0.0)]
            up = ustar(pair, K, grid); ut = ustar(tri, K, grid); us = ustar(pair_side, K, grid)
            o = K if K % 2 else K - 1
            exact = sin(o * asin(rho)) if o * asin(rho) <= pi / 2 else 1
            print(f"K={K} rho={rho}: u*pair(half=rho)={up:.5f} exact={exact:.5f}  u*tri(circ=rho)={ut:.5f}  u*pair(half=side/2)={us:.5f}", flush=True)
