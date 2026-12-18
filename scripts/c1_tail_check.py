import sys
import numpy as np
import mpmath as mp
mp.mp.dps = 150
out = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

def dd_weights(s):
    K = len(s)
    return [1/mp.fprod(s[i]-s[l] for l in range(K) if l != i) for i in range(K)]

rng = np.random.default_rng(7)
worst = mp.mpf(0); trials = 0; worst_cell = None
for r in ["0.5", "1", "2", "3"]:
    r = mp.mpf(r)
    for n in [1, 2, 4, 6, 10, 16]:
        x = r*r/2
        bound = 16*mp.e**x*mp.fsum(mp.besseli(M, x) for M in range(n+1, n+300))
        for t in range(30):
            nsub = 1 + rng.integers(0, 3)
            pts = {}
            w = {}
            for _ in range(nsub):
                if t % 5 == 0:
                    s = [r*mp.cos(mp.pi*i/(n+1)) for i in range(n+2)]
                else:
                    s = sorted(mp.mpf(float(v)) for v in rng.uniform(-float(r), float(r), n+2))
                beta = mp.mpf(float(rng.normal()))
                for si, wi in zip(s, dd_weights(s)):
                    key = mp.nstr(si, 40)
                    pts[key] = si
                    w[key] = w.get(key, 0) + beta*wi
            keys = list(pts)
            ss = [pts[k] for k in keys]; ww = [w[k] for k in keys]
            tot = mp.fsum(abs(v) for v in ww)
            ww = [2*v/tot for v in ww]
            mom = max(abs(mp.fsum(ww[i]*ss[i]**j for i in range(len(ss)))) for j in range(n+1))
            assert mom < mp.mpf(10)**-100, mom
            val = mp.fsum(ww[i]*ww[l]*mp.e**(ss[i]*ss[l]) for i in range(len(ss)) for l in range(len(ss)))
            ratio = val/bound
            trials += 1
            if ratio > worst:
                worst = ratio; worst_cell = (float(r), n, t)
say("trials:", trials, "max ratio value/bound:", mp.nstr(worst, 6), "at (r,n,trial)", worst_cell)
open(sys.argv[1], "w").write("\n".join(out) + "\n")
