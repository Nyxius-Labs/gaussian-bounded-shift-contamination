import numpy as np, math
from numpy.polynomial import chebyshev as C
from numpy.polynomial.hermite_e import hermegauss
z, w = hermegauss(120); w = w/w.sum()
print("(1) max arg over the disc |g-(1-a)|<=a equals arcsin(a/(1-a)); min |g| = 1-2a")
for a in (0.05, 0.25, 0.45):
    th = np.linspace(0, 2*np.pi, 200001); rad = np.linspace(0, 1, 201)
    G = (1-a) + a*rad[:, None]*np.exp(1j*th[None, :])
    print(a, np.abs(np.angle(G)).max(), math.asin(a/(1-a)), np.abs(G).min(), 1-2*a)
print("(2) Lemma V1: exact alternative mean with a point mass at the bad endpoint")
alpha, h = 0.25, 1.0
for eps in (0.1, 0.05):
    phi0 = math.asin(alpha/(1-alpha)); th = math.asin(eps/(2*h)); kap = phi0/th
    o = next(x for x in range(1, 400, 2) if kap+2 < x <= kap+4)
    c = np.zeros(o+1); c[o] = (-1)**((o-1)//2)
    q = lambda y: C.chebval(y/h, c)
    bad = min((h, -h), key=q)
    Tder = lambda j: math.prod((o*o-l*l)/(2*l+1) for l in range(j))
    def mean(d):
        Y = eps/2 + math.sqrt(d)*z; Yb = bad + math.sqrt(d)*z
        return (1-alpha)*np.sum(w*q(Y)) + alpha*np.sum(w*q(Yb))
    def suff(d):
        E = sum((d/2)**m*Tder(2*m)/(math.factorial(m)*h**(2*m)) for m in range(1, (o+1)//2+1))
        Y = eps/2 + math.sqrt(d)*z
        tau = np.sum(w*(2*np.abs(Y)/h)**o*(np.abs(Y) > h))
        return alpha*E > (1-2*alpha) + (1-alpha)*tau
    ds = np.geomspace(1e-9, 1e-1, 2000)
    cross = next(d for d in ds if mean(d) < 0)
    sf = next(d for d in ds if suff(d))
    print(f"eps {eps} o {o} mean at delta=0 {mean(0.0):.4f}  first delta with negative mean {cross:.3e}  lemma's sufficient delta {sf:.3e}  6(1-2a)h^2/(a o^2(o^2-1)) {6*(1-2*alpha)*h*h/(alpha*o*o*(o*o-1)):.3e}  eps^4 {eps**4:.1e}")
    assert sf >= cross
print("(3) Prop V2(c): sigma^2 Omega^2 - 4 sigma^2 phi0^2/eps^2 stays bounded (sigma_+ = 1)")
for alpha in (0.1, 0.25, 0.45):
    phi0 = math.asin(alpha/(1-alpha))
    vals = []
    for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6):
        Om = 2*(phi0 + math.asin(eps**2) + 2*eps**2)/(eps*(1-eps**2))
        vals.append(Om**2 - 4*phi0**2/eps**2)
    print(alpha, ["%.3f" % v for v in vals], "a+zeta<pi/2 at eps=0.1:", phi0+math.asin(0.01)+0.01 < math.pi/2)
