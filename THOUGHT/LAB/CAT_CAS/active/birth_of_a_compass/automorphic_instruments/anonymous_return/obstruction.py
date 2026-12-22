"""Sharp old-copy boundary for the observed points of weight 52. Post-test.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer partner, center, shift polynomial and periodic remainder from two anonymous banks of complex values
OFF-FRAME: finite reflection search, bounded polynomial and Fourier families, canonical gamma interpolator, high precision
"""
from wire import *
from fractions import Fraction as F
from itertools import combinations
from emit import cusp
b=2
origin=F(b,2)
qs=[(F(1,2),F(7,6)),(F(2,3),F(-5,3)),(F(9,4),F(1,7)),(F(1,5),F(11,5))]
def rev(t):
    return (b-t[0],-t[1])
def z(t):
    return C(R(t[0].numerator)/t[0].denominator,R(t[1].numerator)/t[1].denominator)
def X(t):
    return C(2)**(1-z(t))
raw=[(F(n),F(i,4)) for n in high for i in levels]+[(F(n),F(-i,4)) for n in low for i in levels]+qs+list(map(rev,qs))
need(all((a-z(t)).contains(0) for a,t in zip(targets,qs,strict=True)),"grid")
need(len(raw)==len(set(raw)),"duplicate")
roots=sorted(set(raw+list(map(rev,raw))))
m=len(roots)//2
need(len(roots)==2*m and all(t!=rev(t) for t in roots),"reciprocal classes")
# The same analytic wave supplies nonzero factors at all these locations.
a=load("banks")
key=load("labels")
i=key["left"].index(8)
j=key["right"].index(8)
need(load("prediction")[i]["j"]==j,"witness row")
need(all(not unpack(v).contains(0) for bank in (a["a"][i],a["b"][j]) for row in bank for v in row),"base sample")
need(all(not cusp(52,z(t)+25).contains(0) for t in qs+list(map(rev,qs))+[(origin,F(0))]),"base holdout")
xs=[X(t) for t in roots]
need(all(not x.contains(1) and not x.contains(0) for x in xs),"special point")
dist=min(abs(x-y).lower() for x,y in combinations(xs,2))
need(dist>0,"alias")
# Q(X)=X^2 product (X-u)(X-u^-1); Q(1) determines the central fork.
q1=C(1)
for t in roots:
    if t<rev(t):
        q1*=2-X(t)-X(rev(t))
need(not q1.contains(0),"central normalization")
out=dict(readings=len(raw),reciprocal_classes=m,distinct_roots=2*m,
         minimum_distance=dist.str(12),first_exponent=2*m+4,
         center_multiplier=enc(q1),central_answers=[2,0])
save("obstruction",out)
print(out)
