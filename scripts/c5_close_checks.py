import sys
sys.path.insert(0, ".")
import itertools
import numpy as np
from math import comb, factorial, sqrt, asin, sin, cos, pi, log, lgamma, e, ceil, floor
from numpy.polynomial import chebyshev as Ch
from numpy.polynomial.hermite_e import hermeval
from scipy.optimize import linprog, minimize
from scipy import integrate
from bounds import params, gamma_of, thm3, radius_ok, thm2_new, kmax

out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)

rng = np.random.default_rng(20261218)

def cheb_odd_coeffs(o):
    c = Ch.cheb2poly(np.eye(o + 1)[o]) * (-1) ** ((o - 1) // 2)
    return c

say("== 1. |T_o(iX)| = sum|c_j| X^(2j+1) <= (X+sqrt(X^2+1))^o")
worst1 = 0.0; worst2 = -1.0
for o in range(1, 42, 2):
    c = cheb_odd_coeffs(o)
    for X in np.linspace(0, 6, 61):
        lhs = abs(Ch.chebval(1j * X, np.eye(o + 1)[o]))
        s = sum(abs(c[k]) * X ** k for k in range(o + 1))
        worst1 = max(worst1, abs(lhs - s) / max(1, s))
        worst2 = max(worst2, s / (X + sqrt(X * X + 1)) ** o)
    assert all(c[k] == 0 for k in range(0, o + 1, 2))
say("max relative gap |T_o(iX)| vs sum|c_j|X^(2j+1):", "%.2e" % worst1, "; max sum/(X+sqrt(X^2+1))^o:", "%.6f" % worst2)

def padd(P, Q, s=1.0):
    R = dict(P)
    for k, v in Q.items():
        R[k] = R.get(k, 0.0) + s * v
    return R

def pmul(P, Q):
    R = {}
    for k1, v1 in P.items():
        for k2, v2 in Q.items():
            k = tuple(a + b for a, b in zip(k1, k2))
            R[k] = R.get(k, 0.0) + v1 * v2
    return R

def unit(d, i):
    return tuple(1 if j == i else 0 for j in range(d))

def Fv_poly(o, h, v):
    d = len(v)
    c = cheb_odd_coeffs(o)
    sq = {unit(d, i): 0.0 for i in range(d)}
    sq = {tuple(2 if j == i else 0 for j in range(d)): 1.0 for i in range(d)}
    lin = {unit(d, i): float(v[i]) for i in range(d) if v[i] != 0}
    F = {}
    powj = {tuple([0] * d): 1.0}
    for j in range((o - 1) // 2 + 1):
        a = c[2 * j + 1] / h ** (2 * j + 1)
        F = padd(F, pmul(powj, lin), a)
        powj = pmul(powj, sq)
    return {k: v for k, v in F.items() if v != 0.0}

def peval(P, Y):
    Y = np.atleast_2d(Y).astype(complex) if np.iscomplexobj(Y) else np.atleast_2d(Y)
    s = 0
    for k, v in P.items():
        s = s + v * np.prod(Y ** np.array(k), axis=1)
    return s

def taylor_S(P, t):
    d = len(t)
    T = {}
    for k, v in P.items():
        ranges = [range(ki + 1) for ki in k]
        for beta in itertools.product(*ranges):
            coef = v
            for ki, bi, ti in zip(k, beta, t):
                coef *= comb(ki, bi) * ti ** (ki - bi)
            T[beta] = T.get(beta, 0.0) + coef
    return sum(tv * tv * np.prod([factorial(b) for b in beta]) for beta, tv in T.items())

def hermite_eval(P, X):
    s = 0.0
    for k, v in P.items():
        term = v * np.ones(len(X))
        for i, ki in enumerate(k):
            term = term * hermeval(X[:, i], np.eye(ki + 1)[ki])
        s = s + term
    return s

def lnW_d(o, h, d):
    def lf(R2):
        X = 1 + sqrt(R2) / h
        return 2 * o * log(X + sqrt(X * X + 1)) + (d - 1) * log(max(R2, 1e-300)) - R2 - lgamma(d)
    grid = np.linspace(1e-9, 4 * (o + d) + 50 + 4 * h * h, 4000)
    fm = max(lf(x) for x in grid)
    val, err = integrate.quad(lambda x: np.exp(lf(x) - fm), 0, np.inf, limit=800, points=None)
    return fm + log(val)

def W_d(o, h, d):
    return np.exp(lnW_d(o, h, d))

def gh_nodes(n, d):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    X = np.array(list(itertools.product(x, repeat=d)))
    Wt = np.prod(np.array(list(itertools.product(w, repeat=d))), axis=1)
    return X, Wt

def lnV_d(o, h, d):
    return log(2) + 6 * h * sqrt(o) + o * log(4 / h ** 2) + lgamma(o + d) - lgamma(d)

say("== 2. radial vector witness F_v(y) = q_o(|y|) <v,y>/|y| as a polynomial")
for d in [2, 3]:
    for (o, h) in [(5, 1.0), (9, 1.3), (13, 0.8)]:
        v = rng.normal(size=d); v /= np.linalg.norm(v)
        F = Fv_poly(o, h, v)
        Y = rng.normal(size=(400, d)); Y *= (h * rng.uniform(0, 1, size=(400, 1)) ** (1 / d)) / np.linalg.norm(Y, axis=1, keepdims=True)
        nY = np.linalg.norm(Y, axis=1)
        q = (-1) ** ((o - 1) // 2) * Ch.chebval(nY / h, np.eye(o + 1)[o])
        direct = q * (Y @ v) / nY
        err = np.max(np.abs(peval(F, Y) - direct))
        S = rng.normal(size=(20000, d)); S /= np.linalg.norm(S, axis=1, keepdims=True)
        rad = rng.uniform(0, 1, size=(20000, 1)) ** (1 / d) * h
        sup = np.max(np.abs(peval(F, S * rad)))
        sup_b = np.max(np.abs(peval(F, S * h)))
        say(f"d={d} o={o} h={h}: max|poly - q(|y|)<v,y>/|y|| = {err:.2e}; sup on ball (sampled) = {max(sup, sup_b):.6f} (<= 1)")

say("== 3. sum_i lambda_i F_{v_i} = 0 identically when sum_i lambda_i v_i = 0")
for d in [2, 3]:
    for trial in range(3):
        while True:
            V = rng.normal(size=(d + 1, d)); V /= np.linalg.norm(V, axis=1, keepdims=True)
            res = linprog(np.zeros(d + 1), A_eq=np.vstack([V.T, np.ones(d + 1)]), b_eq=np.r_[np.zeros(d), 1.0], bounds=[(0, None)] * (d + 1), method="highs")
            if res.status == 0:
                lam = res.x; break
        Ftot = {}
        for i in range(d + 1):
            Ftot = padd(Ftot, Fv_poly(11, 1.0, V[i]), lam[i])
        mx = max(abs(x) for x in Ftot.values())
        say(f"d={d} trial {trial}: weights {np.round(lam, 3)}, |sum lambda_i v_i| = {np.linalg.norm(lam @ V):.1e}, max coefficient of sum = {mx:.1e}")

say("== 4. Hermite second moment: S(t) = sum_beta (d^beta F(t))^2/beta! = E|F(t+z)|^2 = E Ftilde(t+g)^2, and S <= W_d <= V_d")
for d in [2, 3]:
    for (o, h) in [(5, 1.0), (7, 0.7), (9, 1.5)]:
        v = rng.normal(size=d); v /= np.linalg.norm(v)
        F = Fv_poly(o, h, v)
        worstS = 0.0
        for trial in range(25):
            t = rng.normal(size=d); t *= h * (1.0 if trial < 12 else rng.uniform()) / np.linalg.norm(t)
            worstS = max(worstS, taylor_S(F, t))
        t = rng.normal(size=d); t *= h / np.linalg.norm(t)
        St = taylor_S(F, t)
        Xg, wg = gh_nodes(o + 3, d)
        Ft = hermite_eval(F, t + Xg)
        mc_h1 = np.sum(wg * Ft); mc_h2 = np.sum(wg * Ft ** 2)
        Xc, wc = gh_nodes(o + 3, 2 * d)
        Zc = (Xc[:, :d] + 1j * Xc[:, d:]) / sqrt(2)
        mc_c = np.sum(wc * np.abs(peval(F, t + Zc)) ** 2)
        F_t = peval(F, t[None])[0]
        Wd = W_d(o, h, d)
        say(f"d={d} o={o} h={h}: S(t)={St:.6g}, quadrature E|F(t+z)|^2={mc_c:.6g}, E Ft(t+g)^2={mc_h2:.6g}; E Ft(t+g)={mc_h1:.6f} vs F(t)={F_t:.4f}; max_t S={worstS:.4g} <= W_d={Wd:.4g} <= V_d={np.exp(lnV_d(o, h, d)):.4g}")
        assert worstS <= Wd <= np.exp(lnV_d(o, h, d))

say("== 4b. W_d <= V_d and monotonicity of W_d on a grid")
bad = 0
for d in [1, 2, 3, 5]:
    for o in [1, 3, 9, 25, 61, 121]:
        for h in [0.2, 0.5, 1.0, 2.0, 5.0, 20.0]:
            lw = lnW_d(o, h, d)
            if lw > lnV_d(o, h, d) + 1e-9:
                bad += 1
            if o > 1 and lnW_d(o - 2, h, d) > lw + 1e-9:
                bad += 1
            if lnW_d(o, h * 1.1, d) > lw + 1e-9:
                bad += 1
say("(144 grid points) violations of ln W_d <= ln V_d, W_d nondecreasing in o, nonincreasing in h:", bad)

say("== 5. smallest enclosing ball: centre in conv(contact points), <= d+1 contact points carry the same ball")
def circ_ball(Y):
    p0 = Y[0]; A = (Y[1:] - p0)
    if len(Y) == 1:
        return p0.copy(), 0.0
    G = A @ A.T
    if np.linalg.matrix_rank(G) < len(A):
        return None
    coef = np.linalg.solve(G, 0.5 * np.sum(A * A, 1))
    c = p0 + coef @ A
    return c, np.linalg.norm(Y[0] - c)

def meb_brute(X):
    d = X.shape[1]; best = None
    for k in range(1, d + 2):
        for S in itertools.combinations(range(len(X)), k):
            cb = circ_ball(X[list(S)])
            if cb is None:
                continue
            c, R = cb
            if np.all(np.linalg.norm(X - c, axis=1) <= R * (1 + 1e-10) + 1e-12) and (best is None or R < best[1]):
                best = (c, R)
    return best

fails = 0; ntests = 0
for d in [2, 3, 4]:
    for t in range(60):
        X = rng.normal(size=(rng.integers(d + 1, 2 * d + 5), d))
        c, R = meb_brute(X)
        dist = np.linalg.norm(X - c, axis=1)
        C = np.where(dist > R * (1 - 1e-9))[0]
        res = linprog(np.zeros(len(C)), A_eq=np.vstack([(X[C] - c).T, np.ones(len(C))]), b_eq=np.r_[np.zeros(d), 1], bounds=[(0, None)] * len(C), method="highs")
        ok_conv = res.status == 0
        sub = C[res.x > 1e-9] if ok_conv else C
        c2, R2 = meb_brute(X[sub])
        ntests += 1
        if not (ok_conv and len(sub) <= d + 1 and abs(R2 - R) < 1e-9 * R and np.linalg.norm(c2 - c) < 1e-8 * R):
            fails += 1
say(f"{ntests} random sets in d=2,3,4 (exact ball by enumeration of circumballs): failures {fails}")

say("== 6. the multi-way test at concrete parameters (alpha=0.25, r=1, eps1=0.1)")
al, r, e1 = 0.25, 1.0, 0.1
P = params(al)
g = gamma_of(al, r, e1)
T3 = thm3(al, r, e1)
th0, h0, o0 = T3["theta0"], T3["h0"], T3["o0"]
psiG, u, phi0 = P["psiG"], P["u"], P["phi0"]
Dst = 4 * (1 - al) * th0 * sin(2 * psiG)
gd = min(g, e1 * sqrt(th0 * sin(2 * psiG)))
say(f"gamma={g:.3e}, gamma_d={gd:.3e}, theta0={th0:.5f}, h0={h0:.5f}, o0={o0}, Delta*={Dst:.5f}, radius condition {radius_ok(al, r, e1)}")
def test_params(rhoU):
    D = 2 * rhoU
    hD = max(r + (D + g) / 2, (D + g) / (2 * sin(psiG)))
    pm = asin((D - g) / (2 * hD)); pp = asin((D + g) / (2 * hD))
    kap = phi0 / pm
    oD = floor(kap + 4)
    if oD % 2 == 0: oD -= 1
    return hD, pm, pp, oD
worst_margin = 1e9; worst_min = 0.0
for d in [2, 3]:
    for trial in range(40):
        rhoU = (e1 + g) / 2 * (1 + 3 * rng.uniform() ** 2)
        hD, pm, pp, oD = test_params(rhoU)
        assert oD <= o0 and hD >= h0 - 1e-12 and oD * pp <= pi / 2
        V = rng.normal(size=(d + 1, d)); V /= np.linalg.norm(V, axis=1, keepdims=True)
        V[-1] = -V[:-1].sum(0); V[-1] /= np.linalg.norm(V[-1])
        k = rng.integers(d + 1)
        F = Fv_poly(oD, hD, V[k])
        dl = rng.normal(size=d); dl *= gd / 2 * rng.uniform() / np.linalg.norm(dl)
        y = rhoU * V[k] + dl
        unc = peval(F, y[None])[0].real
        S = rng.normal(size=(6000, d)); S /= np.linalg.norm(S, axis=1, keepdims=True)
        W = S * (hD * rng.uniform(0, 1, size=(6000, 1)) ** (1 / d))
        mn = min(np.min(peval(F, W).real), np.min(peval(F, S * hD).real))
        worst_min = min(worst_min, mn)
        eta = (gd / (e1 + g)) ** 2
        lb = (1 - al) * (1 - eta) * sin(oD * pm) - al
        assert unc >= (1 - eta) * sin(oD * pm) - 1e-12, (unc, sin(oD * pm))
        mean_worst = (1 - al) * unc + al * mn
        worst_margin = min(worst_margin, mean_worst / (Dst / 4))
say(f"80 random tests: min over the window of F_v (sampled) = {worst_min:.6f} (>= -1); min of (worst-case mean)/(Delta*/4) = {worst_margin:.4f} (>= 1)")

say("== 7. one multi-way test in d=2 (alpha=0.25, r=1, eps1=0.3), equilateral U, truth at a vertex, contamination at the minimiser of the truth's statistic over B(mu, r)")
e1b = 0.3
gb = gamma_of(al, r, e1b); T3b = thm3(al, r, e1b)
hD = max(r + (e1b + 2 * gb) / 2, (e1b + 2 * gb) / (2 * sin(psiG)))
rhoU = (e1b + gb) / 2
pm = asin((2 * rhoU - gb) / (2 * hD)); kap = phi0 / pm; oD = floor(kap + 4); oD -= (oD % 2 == 0)
V = np.array([[cos(2 * pi * i / 3), sin(2 * pi * i / 3)] for i in range(3)])
Fs = [Fv_poly(oD, hD, V[i]) for i in range(3)]
mu = rhoU * V[0]
S = np.array([[cos(t), sin(t)] for t in np.linspace(0, 2 * pi, 721)])
W = np.vstack([mu + S * rr for rr in np.linspace(0, r, 60)])
vals = peval(Fs[0], W).real
s_pt = W[np.argmin(vals)] - mu
lam = np.ones(3) / 3
EZ = np.array([(1 - al) * peval(Fs[i], mu[None])[0].real + al * peval(Fs[i], (mu + s_pt)[None])[0].real for i in range(3)])
Dl = 2 * (1 - al) * (sin(oD * pm) - u)
say(f"o_D={oD}, h_D={hD:.4f}, rho_U={rhoU:.4f}; worst contamination point |s|={np.linalg.norm(s_pt):.3f} with F_v={vals.min():.4f}; exact means E Z_i = {np.round(EZ, 5)}; sum lambda_i E Z_i = {lam @ EZ:.1e}; E Z_truth = {EZ[0]:.5f} >= Delta_D/2 = {Dl / 2:.5f}")
assert EZ[0] >= Dl / 2 - 1e-12

say("== 8. exponent in dimension d against dimension 1 (alpha=0.25, r=1)")
def upper_d(al, r, eps, d):
    P = params(al)
    g = gamma_of(al, r, eps)
    e1 = eps - 2 * g
    T = thm3(al, r, e1)
    assert e1 / 2 + gamma_of(al, r, e1) <= eps / 2
    g1 = gamma_of(al, r, e1)
    gd = min(g1, e1 * sqrt(T["theta0"] * sin(2 * P["psiG"])))
    lnLd = d * log(2 * P["A"] * sqrt(d) / gd + 2)
    lnN = (d + 1) * lnLd
    B = ceil(2 * (d + 1) ** 2 * (log(6) + lnN))
    o0, h0 = T["o0"], T["h0"]
    lnest = o0 * log(4 * o0 / (e * h0 * h0)) + 6 * h0 * sqrt(o0) + 0.5 * log(o0) + (d - 1) * log(o0 + d) + log(66 * e * (d + 1) * B) + 2 * log(1 / T["Dstar"])
    mb = ceil(32 * (d + 1) * W_d(o0, h0, d) / T["Dstar"] ** 2) if o0 < 400 else None
    if mb is not None:
        assert log(mb * B) <= lnest + 1e-9
    lnnmed = log(ceil(log(12 * d) / (2 * P["p1"] ** 2)))
    return np.logaddexp(lnest, lnnmed), T
for d in [1, 2, 3, 10]:
    row = []
    for eps in [1e-2, 1e-3, 1e-5, 1e-7, 1e-9]:
        U, T = upper_d(0.25, 1.0, eps, d)
        k, _ = kmax(0.25, 1.0, eps)
        lead = k * log(4 * k / (e * 1.0))
        lo = thm2_new(0.25, 1.0, eps)
        row.append(f"eps={eps:g}: up/low={U / lo:.4f} (up-low)/(sqrt k+ln(1/eps))={(U - lo) / (sqrt(k) + log(1 / eps)):.2f}")
    say(f"d={d}: " + "; ".join(row))

open(sys.argv[1] if len(sys.argv) > 1 else "./c5_close_checks.out", "w").write("\n".join(out) + "\n")
