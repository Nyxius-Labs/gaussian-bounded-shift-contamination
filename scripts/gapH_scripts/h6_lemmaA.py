import numpy as np, mpmath as mp
mp.mp.dps=50
def tail(z,K): return 2*mp.nsum(lambda n: abs(mp.besselj(int(n),z)),[K+1,K+600])
worst=-1e9; cnt=0
for z in [0.1,0.5,1,3,10,30,100,300,1000]:
    for eta in [0.5,1e-2,1e-5,1e-10,1e-20,1e-40]:
        l=np.log(8/eta)
        m=max(int(np.ceil(4*(z+1)**(1/3)*(l+np.log(z+1))**(2/3))), int(np.ceil(6*np.log(64/eta)))+8)
        K=int(np.ceil(z))+m; t=tail(z,K); cnt+=1
        worst=max(worst,float(mp.log(t))-np.log(eta))
        # also: m <= 0.75 z + M(eta), M = 3*(ln(e/eta)+3) + 6 ln(64/eta)+10 ?
print("Lemma A' cases",cnt,"max log(eta_K/eta) (must be <=0):",worst)
# Young-type bound m(z) <= 0.75 z + M(eta) with M(eta)=4.5*ln(e/eta)+6*ln(64/eta)+20
worst=-1e9
for z in np.logspace(-2,5,400):
    for eta in [0.5,1e-2,1e-5,1e-10,1e-20,1e-40]:
        l=np.log(8/eta)
        m=max(int(np.ceil(4*(z+1)**(1/3)*(l+np.log(z+1))**(2/3))), int(np.ceil(6*np.log(64/eta)))+8)
        M=6*np.log(64/eta)+15
        worst=max(worst,m-0.75*z-M)
print("max m - 0.75 z - M (must be <=0):",worst)
