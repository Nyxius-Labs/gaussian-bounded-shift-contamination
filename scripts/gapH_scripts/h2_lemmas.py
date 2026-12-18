import numpy as np, mpmath as mp
from scipy import integrate
mp.mp.dps=40
# N1: Kapteyn |J_n(z)| <= exp(-n(artanh q - q)), q=sqrt(1-(z/n)^2), and artanh q - q >= q^3/3
worst=-1e9
for z in [1,5,20,60,150,400]:
    for n in range(int(np.ceil(z))+1, int(3*z)+40, max(1,int(z//40))):
        q=mp.sqrt(1-(mp.mpf(z)/n)**2)
        lhs=abs(mp.besselj(n,z)); kap=mp.e**(-n*(mp.atanh(q)-q)); weak=mp.e**(-n*q**3/3)
        worst=max(worst, float(mp.log(lhs)-mp.log(kap)), float(mp.log(kap)-mp.log(weak)))
print("N1 max log-ratio (must be <=0):",worst)
# truncation tail bound: 2 sum_{n>K}|J_n(z)| <= 2[e^{-A}/beta + 5 e^{-0.43K}], K=z+m
worst=-1e9
for z in [5,20,60,150,400]:
    for m in [2,5,10,20,40]:
        K=int(np.ceil(z))+m; mm=K-z
        tail=2*mp.nsum(lambda n: abs(mp.besselj(int(n),z)), [K+1, K+400])
        A=mm**1.5/(3*np.sqrt(2*K)); be=np.sqrt(mm)/(2*np.sqrt(2*K))
        bd=2*(np.exp(-A)/be+5*np.exp(-0.43*K))
        worst=max(worst,float(mp.log(tail))-np.log(bd))
print("N1b max log(tail/bound) (must be <=0):",worst)
# N2: E[exp(K' sqrt(2X/H)) 1{X>0}], X=sqrt(nu)Z-a, <= exp(-a^2/(4nu)) when a^3>=2K'^2 nu^2/H
worst=-1e9
for H in [0.5,1,3]:
  for nu in [1e-4,1e-3,1e-2,0.1]:
    for Kp in [3,10,30,100]:
        a=(2*Kp**2*nu**2/H)**(1/3)*np.array([1,1.5,3])
        for aa in a:
            f=lambda z: np.exp(Kp*np.sqrt(2*max(np.sqrt(nu)*z-aa,0)/H)-z*z/2)/np.sqrt(2*np.pi)
            v,_=integrate.quad(f,aa/np.sqrt(nu),aa/np.sqrt(nu)+60,limit=400)
            if v>0: worst=max(worst,np.log(v)+aa**2/(4*nu))
print("N2 max log(E/bound) (must be <=0):",worst)
# N3: Markov-based S bound for random polynomials of degree K on [-H,H]
from numpy.polynomial import chebyshev as C
rng=np.random.default_rng(0); worst=-1e9
def VK(K,H):
    t=1.0; s=1.0
    for m in range(K):
        t*= (K*K-m*m)/(2*m+1); s+= t*t/(np.prod(np.arange(1,m+2,dtype=float))*H**(2*m+2))
    return s
for K in [4,9,16,25]:
  for H in [0.7,1.5]:
    for trial in range(30):
        c=rng.standard_normal(K+1)/np.arange(1,K+2)**rng.uniform(0,2)
        y=np.linspace(-3*H,3*H,3001); x=y/H
        Pn=np.max(np.abs(C.chebval(np.linspace(-1,1,20001),c)))
        v=rng.uniform(0,1); S=np.zeros_like(y); d=c.copy(); fac=1.0
        for m in range(K+1):
            S+= v**m*(C.chebval(x,d)/H**m)**2/fac; d=C.chebder(d); fac*=(m+1)
        bound=Pn**2*VK(K,H)*np.where(np.abs(x)<=1,1.0,np.cosh(K*np.arccosh(np.maximum(np.abs(x),1)))**2)
        worst=max(worst,np.max(np.log(S)-np.log(bound)))
print("N3 max log(S/bound) (must be <=0):",worst)
