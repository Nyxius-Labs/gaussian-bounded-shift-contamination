import numpy as np
from scipy.stats import norm, binom
rng=np.random.default_rng(1)
for al in [0.1,0.25,0.4,0.45]:
    u=al/(1-al); tau=norm.ppf((1+u)/2); A=tau+1; p1=(1-al)*(norm.cdf(-tau)-norm.cdf(-tau-1))
    n=int(np.ceil(np.log(12)/(2*p1**2))); pb=al+(1-al)*norm.cdf(-A)
    exact=2*binom.sf(np.ceil(n/2)-1,n,pb)
    # Monte Carlo, worst adversary: all shifts at -infinity side, sigma in {0,0.3,1}
    worst=0
    for sig in [0.0,0.3,1.0]:
        R=4000; x=np.where(rng.random((R,n))<al,-1e9,sig*rng.standard_normal((R,n)))
        M=np.sort(x,1)[:,int(np.ceil(n/2))-1]; worst=max(worst,np.mean(np.abs(M)>A))
    print(f"alpha={al} tau={tau:.3f} A={A:.3f} p1={p1:.4f} n_med={n} pb={pb:.4f} 1/2-pb={0.5-pb:.4f} exact_bound={exact:.4f} MC_fail(worst)={worst:.4f} (target<=1/6=0.1667)")
