import sys
import mpmath as mp
from math import asin, sin, cos, pi
sys.path.insert(0, ".")
mp.mp.dps = 30
out = []
def say(*x):
    s = " ".join(str(v) for v in x); print(s); out.append(s)

def eq_measure_parts(beta, gam, delta):
    # chebyshev-type substitutions remove the square-root endpoint singularities
    wg = lambda t: beta + (gam - beta)*(1 - mp.cos(t))/2
    I1 = mp.quad(lambda t: 1/mp.sqrt(wg(t)*(delta - wg(t))), [0, mp.pi])
    Iw = mp.quad(lambda t: wg(t)/mp.sqrt(wg(t)*(delta - wg(t))), [0, mp.pi])
    w0 = Iw/I1
    w1 = lambda t: beta*(1 - mp.cos(t))/2
    def mu_left(x):
        tx = mp.acos(1 - 2*x/beta)
        return mp.quad(lambda t: (w0 - w1(t))/(mp.pi*mp.sqrt((gam - w1(t))*(delta - w1(t)))), [0, tx])
    w2 = lambda t: gam + (delta - gam)*(1 - mp.cos(t))/2
    m2 = mp.quad(lambda t: (w2(t) - w0)/(mp.pi*mp.sqrt(w2(t)*(w2(t) - beta))), [0, mp.pi])
    m1 = mu_left(beta)
    return w0, m1, m2, mu_left

def bisect(f, lo, hi):
    flo = f(lo)
    for _ in range(90):
        mid = (lo + hi)/2
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi)/2

def lam_formula(a, b, o, s):
    beta, delta = mp.mpf(b)**2, mp.mpf(a)**2
    f = lambda c: eq_measure_parts(beta, c*c, delta)[2] - mp.mpf(2)/o
    lo, hi = mp.mpf(b)*(1 + mp.mpf(10)**-9), mp.mpf(a)*(1 - mp.mpf(10)**-9)
    if f(lo) <= 0:
        return None, None
    c = mp.findroot(f, (lo, hi), solver="bisect") if False else bisect(f, lo, hi)
    w0, m1, m2, mu_left = eq_measure_parts(beta, c*c, delta)
    mu0 = mu_left(mp.mpf(s)**2)
    return mp.sin(o*mp.pi/2*mu0), (c, m1 + m2, o*mu0)

def main():
    cases = [(1, 0.1, 11, 0.510365), (1, 0.1, 15, 0.678081), (1, 0.1, 19, 0.816664),
             (1, 0.05, 11, 0.265323), (1, 0.05, 15, 0.361054), (1, 0.05, 19, 0.454275),
             (1, 0.2, 7, 0.610604), (1, 0.2, 11, 0.889728), (1, 0.02, 19, 0.187215),
             (2, 0.1, 11, 0.265323), (2, 0.1, 15, 0.361054), (2, 0.1, 19, 0.454275)]
    say("r eps o | a cos(pi/o) > b | LP value | formula | c | total mass | o*mu([0,s^2])")
    for (r, eps, o, lp) in cases:
        a = r + eps/2; b = r - eps/2
        undecided = a*cos(pi/o) > b
        val, info = lam_formula(a, b, o, eps/2)
        if val is None:
            say(r, eps, o, undecided, lp, "no solution (measure condition fails at c=b)")
        else:
            say(r, eps, o, undecided, lp, mp.nstr(val, 8), mp.nstr(info[0], 8), mp.nstr(info[1], 10), mp.nstr(info[2], 6))
    open(sys.argv[1], "w").write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
