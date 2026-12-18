import itertools, math
from fractions import Fraction
from collections import defaultdict
import mpmath as mp
def fischer_brute(d, m):
    poly = {tuple([0]*d): 1}
    for _ in range(m):
        new = defaultdict(int)
        for b, c in poly.items():
            for i in range(d):
                bb = list(b); bb[i] += 2; new[tuple(bb)] += c
        poly = new
    tot = 0
    for b, c in poly.items():
        bb = list(b); bb[0] += 1
        tot += c*c*math.prod(math.factorial(x) for x in bb)
    return tot
def fischer_formula(d, m):
    return Fraction(2**m*math.factorial(m))*math.prod(2*j+d for j in range(1, m+1))
print("(a) Fischer norm of |y|^{2m} y_1: brute force vs 2^m m! prod_{j<=m}(2j+d)")
bad = 0
for d in (1, 2, 3, 4):
    for m in range(0, 6):
        b, f = fischer_brute(d, m), fischer_formula(d, m)
        bad += (b != f)
print("mismatches:", bad, "(d=1..4, m=0..5)")
mp.mp.dps = 50
def cheb_coeffs(o):
    c = mp.chebyt  # not used
    T = [[1], [0, 1]]
    for n in range(2, o+1):
        a = [0]+[2*x for x in T[-1]]
        b = T[-2]+[0]*(len(a)-len(T[-2]))
        T.append([x-y for x, y in zip(a, b)])
    return T[o]
def lnratio(o, d, h=1):
    co = cheb_coeffs(o); m = (o-1)//2
    num = mp.mpf(0); den = mp.mpf(0)
    for j in range(m+1):
        cj = mp.mpf(co[2*j+1])**2*mp.mpf(h)**(-4*j-2)
        num += cj*2**j*mp.factorial(j)*mp.fprod([2*i+d for i in range(1, j+1)])
        den += cj*mp.factorial(2*j+1)
    return mp.log(num/den)
print("(b) ln[ E F~_v(g)^2 / E q~_o(g)^2 ] at the centre, h = 1, against ((d-1)/2) ln o and Prop 17's (d-1) ln(o+d)")
for d in (2, 3, 10):
    for o in (11, 51, 201, 1001):
        print(d, o, float(lnratio(o, d)), (d-1)/2*math.log(o), (d-1)*math.log(o+d))
print("(c) d >> o: ln ratio against (m) ln(d/(2m+1)) + ... and (d-1) ln(o+d)")
for d in (100, 1000, 10**5):
    for o in (11, 51):
        m = (o-1)//2
        print(d, o, float(lnratio(o, d)), sum(math.log((2*j+d)/(2*j+1)) for j in range(1, m+1)), (d-1)*math.log(o+d))
