"""Rational proof of the third-window sign change. No Euler or gamma evaluations.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test the off-axis Picard prediction with Euler data and spatial integrals, isolate the radial invariant
OFF-FRAME: one occupied Gaussian window, full-level inversion at low height, real normalized traces and bounded noise
"""
from fractions import Fraction as Q
from pathlib import Path
import json
def must(flag):
    if not flag:
        raise ValueError("inequality")
def data(name):
    a=json.loads(Path("../picard_unpaired/"+name+".json").read_text())
    must(a["center"]=="64.64224840134801")
    return {(i,j):(Q(l,a["scale"]),Q(u,a["scale"])) for i,j,l,u in a["rows"]}
W=data("odd")
E=data("cosine")
must(W[4,1]==(1,1) and E[17,0][1]<-Q(81,100))
# d^2 = C(4+i)^2-C(17), so d>9/10.
must(-Q(12,1000)<W[2,1][0]<=W[2,1][1]<-Q(11,1000))
must(W[3,2][1]<-Q(86,100))
def sine(i,j,h):
    a,b=1,0
    for _ in range(h):
        a,b=a*i+b*j,b*i-a*j
    return Q(b,(i*i+j*j)**(h//2))
# |c|<=sqrt(q)+1/sqrt(q). At q>=5, x<=q^(-2),
# |1-D_local| <= |c|*x+x^2 < 1/8. Hence 2/3<Re D_pair<4/3.
must(Q(6,5)*Q(1,10)+Q(1,625)<Q(1,8))
must(2*Q(1,8)+Q(1,64)<Q(1,3))
for h in (4,8):
    a,b,c=[sine(i,j,h) for i,j in ((2,1),(3,2),(4,1))]
    must(a*b>0 and abs(a)>Q(1,2) and abs(b)>Q(7,10))
    must((1 if h==4 else -1)*c*a>0)
    # At 4.5 compare absolute tangents after cancelling 2d.
    # x13 > 1/(2*13^2), x5 < 1/5^2, 1-x13^2>99/100.
    must(13<2**4)
    lower=Q(86,100)*abs(b)*Q(1,2*13**2)*Q(99,100)*Q(3,4)
    upper=Q(12,1000)*abs(a)*Q(1,25)*Q(3,2)
    must(lower>upper)
    # At 24 use the first log coefficient. For k>=2 at 5
    # bound by 8 sum 5^(-11k). For all others sum all n>=13.
    first=4*Q(9,10)*Q(11,1000)*abs(a)*Q(1,5**12)
    tail=8*Q(1,5**22)/(1-Q(1,5**11))+Q(8,10*12**10)
    must(first>tail)
    print(h,"tangent ratio >",float(lower/upper),"leading / rest >",float(first/tail))
