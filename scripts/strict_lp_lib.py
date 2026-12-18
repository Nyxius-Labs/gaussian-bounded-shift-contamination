import sys
import numpy as np
from math import asin, pi, floor, sin, cos
from scipy.optimize import linprog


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

