import sys
import numpy as np
import mpmath as mp
from math import comb

mp.mp.dps = 60
out = []
def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)

def T_derivs_at_1(o):
    a = [mp.mpf(1)]
    for l in range(o):
        a.append(a[-1] * mp.mpf(o*o - l*l) / (2*l + 1))
    return a

def lnV_exact(o, h):
    a = T_derivs_at_1(o)
    h = mp.mpf(h)
    s = mp.fsum(a[m]**2 / (mp.factorial(m) * h**(2*m)) for m in range(o+1))
    return mp.log(s)

def ln_term_o(o, h):
    h = mp.mpf(h)
    return (o-1)*mp.log(4) + mp.log(mp.factorial(o)) - 2*o*mp.log(h)

say("== 1. top derivative T_o^(o)(1) = 2^(o-1) o!")
bad = 0
for o in list(range(1, 60, 2)) + [101, 301]:
    a = T_derivs_at_1(o)
    if abs(a[o] / (mp.mpf(2)**(o-1) * mp.factorial(o)) - 1) > mp.mpf(10)**-50:
        bad += 1
say("mismatches:", bad)

say("== 2. ratio inequality term_{o-i}/term_{o-i+1} <= o h^2 / i^2 (exact rational check)")
bad = 0; cnt = 0
from fractions import Fraction
for o in range(1, 80, 2):
    for i in range(1, o+1):
        m = o - i
        lhs = Fraction((m+1)*(2*m+1)**2, (o*o - m*m)**2)
        rhs = Fraction(o, i*i)
        cnt += 1
        if lhs > rhs: bad += 1
say("pairs checked:", cnt, "violations:", bad)

say("== 3. V_o bound: exact ln V_o <= ln term_o + ln I_0(2h sqrt o) <= o ln(4o/(e h^2)) + 2h sqrt(o) + 0.5 ln o")
worst1 = mp.inf; worst2 = mp.inf; rows = []
for h in ["0.01", "0.1", "0.5", "1", "3", "10", "30", "100"]:
    for o in [1, 3, 5, 7, 11, 21, 51, 101, 301, 1001, 3001]:
        L = lnV_exact(o, h)
        B1 = ln_term_o(o, h) + mp.log(mp.besseli(0, 2*mp.mpf(h)*mp.sqrt(o)))
        B2 = o*mp.log(4*o/(mp.e*mp.mpf(h)**2)) + 2*mp.mpf(h)*mp.sqrt(o) + mp.log(o)/2
        worst1 = min(worst1, B1 - L); worst2 = min(worst2, B2 - B1)
        if o in (1001, 3001) and h in ("1", "3", "10"):
            old = o*mp.log(mp.e**3*o/(4*mp.mpf(h)**2)) + mp.log(mp.e*(o+1)/(4*mp.pi*mp.sqrt(o)))
            rows.append((h, o, float(L), float(B2 - L), float(old - L), float(L - o*mp.log(4*o/(mp.e*mp.mpf(h)**2))), float(2*mp.mpf(h)*mp.sqrt(o))))
say("min (Bessel bound - exact):", mp.nstr(worst1, 6), " min (simplified - Bessel bound):", mp.nstr(worst2, 6))
say("h, o, lnV, new-lnV, old-lnV, lnV - o ln(4o/(eh^2)), 2h sqrt o")
for r in rows: say("%s %d %.1f %.2f %.1f %.2f %.2f" % r)

say("== 4. Chebyshev coefficients of exp(a x y) against eps_p eps_q I_{(p+q)/2}(a/2) I_{|p-q|/2}(a/2)")
def cheb2d_coeffs(a, N):
    M = 4*N
    k = np.arange(M)
    th = (k + 0.5) * np.pi / M
    x = np.cos(th)
    F = np.exp(a * np.outer(x, x))
    C = np.zeros((N, N))
    cos_p = np.cos(np.outer(np.arange(N), th))
    C = (2.0/M)**2 * cos_p @ F @ cos_p.T
    C[0, :] /= 2; C[:, 0] /= 2
    return C
maxerr = 0.0
for a in [0.5, 1.0, 4.0, 9.0]:
    N = 40
    C = cheb2d_coeffs(a, N)
    for p in range(N - 8):
        for q in range(N - 8):
            if (p + q) % 2:
                pred = 0.0
            else:
                ep = 1 if p == 0 else 2
                eq = 1 if q == 0 else 2
                pred = float(ep * eq * mp.besseli((p+q)//2, a/2) * mp.besseli(abs(p-q)//2, a/2))
            maxerr = max(maxerr, abs(C[p, q] - pred))
say("max abs coefficient error (a in .5,1,4,9; p,q<32):", "%.2e" % maxerr)

say("== 5. Bessel inequalities")
bad = 0; cnt = 0
for x in ["0.01", "0.3", "1", "2.5", "8", "20", "50"]:
    x = mp.mpf(x)
    for nu in range(0, 200, 3):
        cnt += 1
        I0 = mp.besseli(nu, x); I1 = mp.besseli(nu+1, x)
        if I1 > x/(2*(nu+1)) * I0 * (1 + mp.mpf(10)**-40): bad += 1
        if I0 > (x/2)**nu / mp.factorial(nu) * mp.e**(x**2/(4*(nu+1))) * (1 + mp.mpf(10)**-40): bad += 1
say("cases:", cnt, "violations:", bad)

say("== 6. sum identity: sum_{p,q>n} c_pq = 4 sum_{M>n} I_M [I_0 + 2 sum_{d=1}^{M-n-1} I_d] <= 4 e^x sum_{M>n} I_M")
bad = 0
for a in [1, 4, 16]:
    x = mp.mpf(a)/2
    for n in [0, 3, 10, 25]:
        P = 120
        direct = mp.fsum(4*mp.besseli((p+q)//2, x)*mp.besseli(abs(p-q)//2, x)
                         for p in range(n+1, P) for q in range(n+1, P) if (p+q) % 2 == 0)
        formula = mp.fsum(4*mp.besseli(M, x)*(mp.besseli(0, x) + 2*mp.fsum(mp.besseli(d, x) for d in range(1, M-n)))
                          for M in range(n+1, P))
        bound = 4*mp.e**x*mp.fsum(mp.besseli(M, x) for M in range(n+1, P+60))
        if abs(direct/formula - 1) > mp.mpf(10)**-20 or formula > bound: bad += 1
say("violations:", bad)

say("== 7. tail lemma on signed measures: see c1_tail_check.py (exact arithmetic; float64 null spaces are too inexact for this check)")

say("== 8. new Theorem 2 versus old, on k'+2 >= 2 r^2, k' >= 2 even")
def lb_old(k, r, al):
    return (k+1)*mp.log((k+1)/(mp.e*r*r)) - mp.log(36/(1-al))
def lb_new(k, r, al):
    return (k+1)*mp.log(4*(k+1)/(mp.e*r*r)) - mp.mpf(17)/32*r*r - mp.log(19/(1-al))
def lb_new_exact(k, r, al):
    x = r*r/2
    tail = mp.fsum(mp.besseli(M, x) for M in range(k+1, k+400))
    chi2 = 16/(1-al)*mp.e**x*tail
    return mp.log(mp.mpf(2)/(9*chi2))
bad = 0; minimprov = mp.inf; slack = mp.inf; cnt = 0
for al in [mp.mpf("0.05"), mp.mpf("0.25"), mp.mpf("0.45")]:
    for r in [mp.mpf("0.3"), mp.mpf(1), mp.mpf(2), mp.mpf(5), mp.mpf(10)]:
        for k in range(2, 600, 2):
            if k+2 < 2*r*r: continue
            cnt += 1
            e = lb_new_exact(k, r, al); n_ = lb_new(k, r, al); o_ = lb_old(k, r, al)
            slack = min(slack, e - n_)
            minimprov = min(minimprov, n_ - o_)
            if e < n_ or n_ < o_: bad += 1
say("cells:", cnt, "violations:", bad, "min(exact-Bessel bound - display):", mp.nstr(slack, 5), "min(new - old):", mp.nstr(minimprov, 5))

open(sys.argv[1] if len(sys.argv) > 1 else "/dev/null", "w").write("\n".join(out) + "\n")
