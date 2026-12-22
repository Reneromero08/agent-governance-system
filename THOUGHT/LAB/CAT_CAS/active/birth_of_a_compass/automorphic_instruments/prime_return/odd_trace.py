"""Independent principal trace test with a nonsimple pair of primes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer an arithmetic field and recover the prime actions missing from one nonprincipal theta wave
OFF-FRAME: quadratic ideals, Fourier-shell access, a fixed real angular normalization and an odd order at two
"""
from base import *
import trace as moments
import unfold
guard([],"odd_reference")
d,h=4027,1
a=R(".098")
need(2*R.pi()/R(d).sqrt()>a and R(1).cos()*a>R(".052"),"strip")
alias=8*R(2).exp()*120/R(".052")**6/a**2/((48*R.pi()).exp()-1)
y=R(7).exp()
X=2049*a
cut=8*y**4*a*(-a*y).exp()
tail=15*24*2049*X*(-X).exp()
point=24*2049*(X/2)*(-X/2).exp()
need((R(2050)/2049)**2*(-a/2).exp()<1-R(1)/24,"rate")
need(cut+tail+alias<R("1e-29") and point<R("1e-34"),"budget")
print("upper errors",cut.str(6),alias.str(6),point.str(6))
m=moments.audit(d,h,13,17,2048,True)
s=unfold.integrate(d,h,m,2048,168)
save("odd_reference",dict(matrix=m,measurements=s))
