import numpy as np, itertools, math
from fractions import Fraction
from scipy.stats import chi2
print("(i) P(chi2_d <= d/2) < 2/3, and Chernoff bound for d>=5")
for d in range(1, 9):
    print(d, chi2.cdf(d/2, d), (0.5*np.exp(0.5))**(d/2))
worst = max(chi2.cdf(d/2, d) for d in range(1, 200001))
print("max over d<=2e5 of P(chi2_d<=d/2):", worst)
print("Chernoff threshold d/2 >", math.log(1.5)/math.log(1/(0.5*math.exp(0.5))))
print("(ii) Psi ratio")
def Psi(e, r):
    if r <= e: return math.log(1/e)
    if r <= 1/e: return (r/e)*math.log(math.e/(r*e))
    return e**-2
a = (7/8)/math.sqrt(2)
Bth = max((1/a)*(2+(1+math.log(1/a))/math.log(10)), 1/a**2)
mx = 0
for e in np.geomspace(1e-9, 0.1, 400):
    for r in np.geomspace(e*1e-3, 1e3/e, 3000):
        mx = max(mx, Psi(a*e, r)/Psi(e, r))
print("a", a, "max ratio", mx, "bound B", Bth)
print("(iii) ln(29d+21) <= 1.71*ln(10) + ln d:", all(math.log(29*d+21) <= 1.71*math.log(10)+math.log(d) for d in range(1, 10**6, 7)))
print("m = ceil(18 ln(3*5^d)) <= 29d+21:", all(math.ceil(18*math.log(3*5**d)) <= 29*d+21 for d in range(1, 3000)))
