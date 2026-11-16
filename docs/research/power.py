# Illustrative MDE calculations using Miller (2024) Eq. 10:
# delta = (z_{a/2}+z_b) * sqrt((omega2 + sA2/KA + sB2/KB)/n)
from statistics import NormalDist
z=NormalDist().inv_cdf
za=z(1-0.05/2); zb=z(0.80)
print("z_a/2=%.4f z_b=%.4f sum=%.4f"%(za,zb,za+zb))
n=500
# (1) Miller's own illustrative parameters (omega2=1/9, sigma2=1/6), n=500
for K in (1,2,4,8,16):
    d=(za+zb)*((1/9+2*(1/6)/K)/n)**0.5
    print("Miller params n=500 K=%2d  MDE=%.3f"%(K,d))
# sanity check: Miller's worked example n=198, K 1->10 gives 13.2% -> 7.5%
for K in (1,10):
    print("check n=198 K=%d MDE=%.3f"%(K,(za+zb)*((1/9+2*(1/6)/K)/198)**0.5))
# (2) greedy decoding, binary scores, paired: Var(diff_i) = p_disc - delta^2 ~ p_disc
for pd in (0.10,0.15,0.20,0.25,0.30):
    print("greedy paired n=500 p_discordant=%.2f MDE~=%.3f"%(pd,(za+zb)*(pd/n)**0.5))
# (3) Wilson 95% CI half-width at p=0.5 and p=0.8 for subgroup sizes
import math
def wilson(p,n,z=1.96):
    c=(p+z*z/(2*n))/(1+z*z/n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); return c-h,c+h
for nn in (43,134,500):
    for p in (0.5,0.8):
        lo,hi=wilson(p,nn); print("Wilson n=%3d p=%.1f CI=(%.3f,%.3f) halfwidth~%.3f"%(nn,p,lo,hi,(hi-lo)/2))
