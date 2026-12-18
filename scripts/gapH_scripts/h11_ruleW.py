import numpy as np
import sys; sys.path.insert(0,".")
from h9_thresholds import mfun
rng=np.random.default_rng(3); worst=-1e9
for _ in range(200000):
    om=10**rng.uniform(-1,4); hs=10**rng.uniform(-1,1.5); nu=10**rng.uniform(-12,0); eta=10**rng.uniform(-30,-0.3)
    A=rng.uniform(0,15); a1=10**rng.uniform(-4,0)*rng.integers(0,2)
    Mb=6*np.log(64/eta)+17
    a=max(a1,A*np.sqrt(nu),15*om*nu,(200*om**2*hs*nu**2)**(1/3),(32*Mb**2*nu**2)**0.25,(32*Mb**2*nu**2/hs)**(1/3))
    H=hs+a; z=om*H; K=np.ceil(z)+mfun(z,eta)
    worst=max(worst,np.log(8*K**2*nu**2/H)-3*np.log(a))
print("rule (W): max log(8K^2nu^2/H / a^3) over 2e5 random parameter sets (must be <=0):",worst)
