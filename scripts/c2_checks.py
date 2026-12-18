import sys
sys.path.insert(0, ".")
import numpy as np
from math import log, sqrt, sin, cos, pi, e, asin
from bounds import params, thm2_old, thm2_new, thm3, gamma_of, radius_ok, parametric, psi, kprime

out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

def consts(al):
    P = params(al)
    u, phi0, psiG, CG, A, nmed = P["u"], P["phi0"], P["psiG"], P["CG"], P["A"], P["nmed"]
    rho = max(CG, 0.5*(1 + 1/u))
    c1 = log(4/e)/(1 + log(2*pi/phi0))
    beta = 2.67*phi0 + 1.4
    omega = 2.67*phi0*rho + 4
    lam = log(6*(276*A/cos(psiG) + 2))
    lamG = log(24*(7*A + 1))
    pos = lambda x: max(0.0, x)
    CII = (beta*max(1.0, log(4*beta/e)) + 2.4*sqrt(beta*phi0/(2*pi)) + 1 + pos(0.5*log(beta/4))
           + log(100*(3 + lam)) + 4 + 2*pos(log(1/(6*(1-al)*sin(2*psiG)))) + log(1 + nmed))
    CI = (omega*(2 + pos(log(4*omega/(e*rho*rho)))) + 2.4*sqrt(phi0*rho*omega/(2*pi)) + pos(0.5*log(omega))
          + log(100*(3 + lam)) + 2*pos(log(rho/(1.5*(1-al)*sin(2*psiG)))) + log(1 + nmed))
    CIII = 10*pi*phi0/log(2*pi*e/phi0)
    c_al = min(1/(2*rho), phi0*c1/pi, 0.75*phi0**2)
    return dict(P=P, rho=rho, c1=c1, beta=beta, omega=omega, lam=lam, lamG=lamG, CI=CI, CII=CII, CIII=CIII,
                C=max(CI, CII, CIII), c=c_al)

def conds(al, eps):
    K = consts(al); P = K["P"]; phi0 = P["phi0"]
    E1 = eps <= 0.098*phi0
    E2 = 2*log(1/eps) >= log(81/(1-al))
    E3 = eps*eps <= phi0/(2*pi*K["rho"])
    E4 = eps*eps <= cos(phi0)/10
    L = log(1/eps)
    E5 = phi0**2/eps**2 >= 4*L + log(12*L + 4*K["lamG"]) + log(1/(1-2*al)) + log(1 + P["nmed"]) + 68.8
    return E1 and E2 and E3 and E4 and E5

def eps_alpha(al):
    grid = np.geomspace(1e-14, 0.5, 4000)
    ok = [conds(al, x) for x in grid]
    i = 0
    while i < len(grid) and ok[i]: i += 1
    return grid[i-1] if i > 0 else None, all(ok[:i])

def prop15_lnn(al, eps):
    P = params(al); phi0 = P["phi0"]; A = P["A"]
    ep = eps*(1-eps**2); kap = eps**2
    Om = 2*(phi0 + 3*kap)/ep
    b = 0.25*(1-al)*cos(phi0)*kap
    assert phi0 + 2.5*kap < pi/2 and cos(phi0 + 2.5*kap) >= 0.5*cos(phi0)
    G = int(Om/(kap/(2*A))) + 1
    lnX = log(4*log(24*G)) + Om*Om - 2*log(b)
    return lnX

def ln_nstar_upper(al, eps, r, K):
    P = K["P"]; nmed = P["nmed"]
    rt1 = K["rho"]*eps; r2 = P["phi0"]/(2*pi*eps)
    if r >= r2:
        lnX = prop15_lnn(al, eps)
        return lnX + 0.01 + log(1 + nmed)
    rr = max(r, rt1)
    g = gamma_of(al, rr, eps); e1 = eps - 2*g
    assert radius_ok(al, rr, e1)
    T = thm3(al, rr, e1)
    return T["new"] + log(1 + nmed)

def ln_nstar_lower(al, eps, r, K):
    P = K["P"]; r2 = P["phi0"]/(2*pi*eps)
    lo = parametric(eps)
    if r >= r2:
        v = thm2_new(al, r2, eps)
        lo = max(lo, v if v is not None else -1e9)
    else:
        v = thm2_old(al, r, eps)
        if v is not None: lo = max(lo, v)
    return lo

def main():
    say("alpha, eps_alpha, conditions monotone below, c_alpha, C_alpha (C_I, C_II, C_III)")
    bad = []; ratios = []
    for al in [0.01, 0.05, 0.1, 0.2, 0.25, 0.3, 0.4, 0.45, 0.49]:
        K = consts(al); P = K["P"]
        ea, mono = eps_alpha(al)
        say("%.2f  eps_alpha=%.3e  mono=%s  c=%.3e  C=%.1f (CI %.1f, CII %.1f, CIII %.2f)" % (al, ea, mono, K["c"], K["C"], K["CI"], K["CII"], K["CIII"]))
        for eps in [ea, ea/3, ea/10, ea/100, ea/1e4]:
            if eps < 1e-12: continue
            rt1 = K["rho"]*eps; r2 = P["phi0"]/(2*pi*eps)
            for r in np.geomspace(eps*1e-2, 30/eps, 90):
                Ps = psi(r, eps)
                up = ln_nstar_upper(al, eps, r, K); lo = ln_nstar_lower(al, eps, r, K)
                ratios.append((up/Ps, lo/Ps))
                if up > K["C"]*Ps: bad.append(("upper", al, eps, r, up/Ps, K["C"]))
                if lo < K["c"]*Ps: bad.append(("lower", al, eps, r, lo/Ps, K["c"]))
                if r >= r2:
                    v3 = thm2_new(al, r2, eps)
                    if v3 is None or v3 < 0.75*P["phi0"]**2/eps**2: bad.append(("III-lower", al, eps, r))
                    if up > 5*P["phi0"]**2/eps**2: bad.append(("III-upper", al, eps, r, up*eps**2/P["phi0"]**2))
                if rt1 <= r <= r2:
                    g = gamma_of(al, r, eps); e1 = eps - 2*g
                    T = thm3(al, r, e1)
                    if not (T["h0"] <= 1.2*r and T["o0"] <= K["beta"]*r/eps and e1 >= 0.9*eps and T["Dstar"] >= 1.5*(1-al)*sin(2*P["psiG"])*eps/r):
                        bad.append(("inter", al, eps, r))
    say("cells:", len(ratios), "violations:", len(bad), bad[:5])
    say("max upper/Psi:", max(x[0] for x in ratios), " min lower/Psi:", min(x[1] for x in ratios))
    open(sys.argv[1], "w").write("\n".join(out) + "\n")

if __name__ == "__main__":
    main()
