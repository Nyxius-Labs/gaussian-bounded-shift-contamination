import numpy as np, sys
sys.path.insert(0,'.')
from h3_cert import *
def mfun(z,eta):
    Y=np.log(8/eta)+np.log(z+1)
    return max(np.ceil(4*(z+1)**(1/3)*Y**(2/3)), np.ceil(6*np.log(64/eta))+8)
def Kbound(Zhi,Zlo,Om,eta,A,wa1):
    Mb=6*np.log(64/eta)+17
    W=wa1+A*np.sqrt(Om)+15*Om+(200*Zhi)**(1/3)*Om**(2/3)+32**0.25*np.sqrt(Mb*Om)+(32*Mb**2/Zlo)**(1/3)*Om**(2/3)
    Z=Zhi+W; return Z+1+mfun(Z,eta)
def bounds(al,r,eps):
    u=al/(1-al); phi0=np.arcsin(u); L=np.log(4/(1-2*al)); C=L/phi0**2; ba=min(phi0/2,(np.pi/2-phi0)/2)
    inv=1/eps+3.1*eps; wa1n=np.sqrt(eps)/np.log(1/eps)
    # near S
    Om=4*(phi0+eps)**2*(C+1.07*eps**3); mD=(1-al)*(np.sin(phi0+eps)-u); eta=np.exp(-Om/2)*mD/16
    A=2*np.sqrt(np.log(48/(np.exp(-Om/2)*mD)))
    Zn=2*(phi0+eps)*r*inv+(phi0+eps)*(1+2.1*eps**2)
    Kn=Kbound(Zn,phi0,Om,eta,A,2*(phi0+eps)/(0.97*eps)*wa1n)
    # far S
    Om=4*(phi0+ba)**2*(C+0.27*eps**3); mD=(1-al)*(np.sin(phi0+ba)-u); eta=np.exp(-Om/2)*mD/16
    A=2*np.sqrt(np.log(48/(np.exp(-Om/2)*mD)))
    Zf=(phi0+ba)*r*inv+(phi0+ba)*(1+eps**2)
    Kf=Kbound(Zf,phi0+ba,Om,eta,A,(phi0+ba)/(0.97*eps)*wa1n)
    # type C
    Om=2*L*(1+1.07*eps**3/C); eta=(1-2*al)/32; A=2*np.sqrt(np.log(96/(1-2*al)))
    Zc=np.sqrt(2)*phi0*(r*inv+1+2.1*eps**2)
    Kc=Kbound(Zc,np.sqrt(2*L)*r,Om,eta,A,0.0)
    klo=2*phi0*r/eps-2
    return Kn,Kf,Kc,klo
if __name__=="__main__":
    print("alpha r | eps_S1 eps_C1 eps_T | eps_far eps_C(K<=k on grid) | Xi*sqrt(eps) at eps=1e-2,1e-4,1e-6,1e-8")
    grid=np.logspace(-1,-10,400)
    for al in [0.1,0.25,0.4]:
        u=al/(1-al); phi0=np.arcsin(u)
        for r in [0.5,1,4]:
            eS1=min(0.1,(np.pi/2-phi0)/4); eC1=((1-2*al)/21)**(1/3); eT=2*phi0*r/(2+r*r/4)
            okf=[bounds(al,r,e)[1]<=bounds(al,r,e)[3] for e in grid]
            okc=[bounds(al,r,e)[2]<=bounds(al,r,e)[3] for e in grid]
            def thr(ok):
                # largest grid eps such that ok holds at it and every smaller grid eps
                for i in range(len(grid)):
                    if all(ok[i:]): return grid[i]
                return np.nan
            xs=[(bounds(al,r,e)[0]-bounds(al,r,e)[3])*np.sqrt(e) for e in [1e-2,1e-4,1e-6,1e-8]]
            print(f"{al} {r} | {eS1:.4f} {eC1:.4f} {eT:.4f} | {thr(okf):.3g} {thr(okc):.3g} | "+" ".join(f"{x:.1f}" for x in xs))
