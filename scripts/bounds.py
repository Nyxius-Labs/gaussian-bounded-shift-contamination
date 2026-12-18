import math
from math import log, sqrt, asin, sin, cos, pi, e, lgamma, ceil, floor
from scipy.stats import norm

def params(al):
    u = al/(1-al)
    phi0 = asin(u)
    psiG = (pi/2 - phi0)/6
    CG = 1/sin(psiG) - 1
    tau = norm.ppf((1+u)/2)
    A = tau + 1
    p1 = (1-al)*(norm.cdf(-tau) - norm.cdf(-tau-1))
    nmed = ceil(log(12)/(2*p1*p1))
    return dict(u=u, phi0=phi0, psiG=psiG, CG=CG, tau=tau, A=A, p1=p1, nmed=nmed)

def largest_odd_le(x):
    if x < 1:
        return None
    o = floor(x)
    if o % 2 == 0:
        o -= 1
    return o

def kmax(al, r, eps):
    P = params(al)
    h = r + eps/2
    kap = P["phi0"]/asin(eps/(2*h))
    o = largest_odd_le(kap)
    return 0 if o is None else o+1, kap

def kprime(al, r, eps):
    P = params(al)
    if r <= eps:
        return None, None
    kap = P["phi0"]/asin(eps/(2*r-eps))
    o = largest_odd_le(kap)
    return (0 if o is None else o+1), kap

def thm2_old(al, r, eps):
    k, kap = kprime(al, r, eps)
    if k is None or kap < 1 or k+2 < 2*r*r:
        return None
    return (k+1)*log((k+1)/(e*r*r)) - log(36/(1-al))

def thm2_new(al, r, eps):
    k, kap = kprime(al, r, eps)
    if k is None or kap < 1 or k+2 < 2*r*r:
        return None
    return (k+1)*log(4*(k+1)/(e*r*r)) - 17/32*r*r - log(19/(1-al))

def parametric(eps):
    return 2*log(1/eps) - log(9/4)

def gamma_of(al, r, eps):
    P = params(al)
    hb = r + eps/2
    th1 = asin(eps/(2*(hb+1)))
    return min(1.0, th1*th1*hb*cos(P["psiG"])/(P["phi0"] + 4*th1))

def radius_ok(al, r, eps):
    P = params(al)
    g = gamma_of(al, r, eps)
    return (eps/2 + g)*(1/sin(P["psiG"]) - 1) <= r

def thm3(al, r, eps):
    P = params(al)
    hb = r + eps/2
    g = gamma_of(al, r, eps)
    h0 = hb + g
    th0 = asin(eps/(2*h0))
    kap0 = P["phi0"]/th0
    o0 = floor(kap0 + 4)
    if o0 % 2 == 0:
        o0 -= 1
    assert kap0 + 2 < o0 <= kap0 + 4
    k0 = o0 - 3
    L = ceil(2*P["A"]/g) + 1
    Dst = 4*(1-al)*th0*sin(2*P["psiG"])
    rest = log(128*log(6*L)) + 2*log(1/Dst) + 0.14
    lnV_new = o0*log(4*o0/(e*h0*h0)) + 2*h0*sqrt(o0) + 0.5*log(o0)
    lnV_old = o0*log(e**3*o0/(4*h0*h0)) + log(e*(o0+1)/(4*pi*sqrt(o0))) if o0 >= 4*h0*h0 else None
    return dict(gamma=g, h0=h0, theta0=th0, kappa0=kap0, o0=o0, k0=k0, L=L, Dstar=Dst,
                new=lnV_new + rest, old=(lnV_old + rest) if lnV_old is not None else None,
                old_hyp=(eps <= P["phi0"]/(pi*h0)), radius=radius_ok(al, r, eps), rest=rest)

def upper_at(al, r, eps, which="new"):
    g = gamma_of(al, r, eps)
    e1 = eps - 2*g
    T = thm3(al, r, e1)
    assert e1/2 + gamma_of(al, r, e1) <= eps/2*(1 + 1e-12)
    return T, e1

def least_radius(al, eps):
    g = gamma_of(al, 1.0, eps)
    lo, hi = 1e-12, 10.0
    def ok(r):
        e1 = eps - 2*gamma_of(al, r, eps)
        return radius_ok(al, r, e1)
    for _ in range(200):
        mid = sqrt(lo*hi)
        if ok(mid):
            hi = mid
        else:
            lo = mid
    return hi

def prop15(al, eps):
    P = params(al)
    phi0 = P["phi0"]
    ep = eps*(1-eps**2)
    kap = eps**2
    Om = 2*(phi0 + 3*kap)/ep
    b = 0.25*(1-al)*cos(phi0)*kap
    if not (phi0 + 2.5*kap < pi/2 and cos(phi0 + 2.5*kap) >= 0.5*cos(phi0)):
        return None
    G = floor(Om/(kap/(2*P["A"]))) + 1
    lnn = log(4*log(24*G)) + Om*Om - 2*log(b)
    return lnn

def psi(r, eps):
    if r <= eps:
        return log(1/eps)
    if r <= 1/eps:
        return (r/eps)*log(e/(r*eps))
    return eps**-2
