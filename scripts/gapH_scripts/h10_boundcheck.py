import numpy as np, sys
sys.path.insert(0,'.')
from h3_cert import *
from h9_thresholds import bounds
worst=-1e9
for al in [0.1,0.25,0.4]:
  u=al/(1-al); phi0=np.arcsin(u); L=np.log(4/(1-2*al)); C=L/phi0**2; ba=min(phi0/2,(np.pi/2-phi0)/2)
  for r in [0.5,1,4]:
    for eps in [0.1,0.05,0.02,0.01]:
      Kn,Kf,Kc,klo=bounds(al,r,eps); w=eps**5; g=eps**3; e1=eps-3*g
      for Dm,kind in [(1,'n'),(1.5,'n'),(2.5,'f'),(10,'f'),(1,'c'),(5,'c')]:
        D=e1+g if Dm==1 else Dm*eps; Dp=D-g
        for frac in [0,0.5,1.0]:
          if kind in 'nf':
            be=eps if kind=='n' else ba; om=2*(phi0+be)/Dp; d=frac*C*Dp**2; nm=d+w
            mD=(1-al)*(np.sin(phi0+be)-u); rho=np.exp(-om**2*nm/2)
            c,H,K,a,et=build('sin',om,r+(D+g)/2,nm,rho*mD/16,np.sqrt(eps)/np.log(1/eps),2*np.sqrt(np.log(48/(rho*mD))))
            B=Kn if kind=='n' else Kf
          else:
            d=C*Dp**2*(1+frac*5)+1e-12 if frac<1 else 1.0; om=np.sqrt(2*L/d); nm=d+w
            c,H,K,a,et=build('cos',om,r+D+g,nm,(1-2*al)/32,0.0,2*np.sqrt(np.log(96/(1-2*al))))
            B=Kc
          worst=max(worst,K-B)
print("max (constructed K - explicit bound) over 648 configs (must be <=0):",worst)
