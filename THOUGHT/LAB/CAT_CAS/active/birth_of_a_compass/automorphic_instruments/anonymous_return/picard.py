"""Theory transfer to the certified Picard window. No raw tape claims.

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
import json
source=json.loads(Path("../picard_occupancy/isolation.json").read_text())
need(source["multiplicity_upper"]==1 and source["power"]==10,"window")
c=R(source["center"])
r=c+R(0,R("1e-10"))
pi=R.pi()
def gamma(s):
    z=C(0,r/2)
    return (s+2+z).gamma()*(s+2-z).gamma()/C(pi)**(2*s)
def canonical(s):
    z=C(0,r/2)
    return (s+2+z).gamma()*(s+2-z).gamma()*(s-2+z).gamma()*(s-2-z).gamma()/C(pi)**(4*s)
def residual(s):
    return ((pi*r).cosh()-(2*pi*s).cos())/2
def quotient(s):
    return gamma(s)/gamma(1-s)
def deg(v):
    return v.arg()*180/pi
def test(x,t):
    s=C(x,t/2)
    d=quotient(s)
    rem=d/canonical(s)
    u=residual(s)
    shift=quotient(s+1)/d
    law=(((s+2)**2+r**2/4)*((s-2)**2+r**2/4))/pi**4
    need((shift-law).contains(0) and (rem-u).contains(0),"continuation")
    need(abs(rem/u-1)<R("1e-5"),"loose comparison")
    return rem
for t in [R(0),R(12),c]:
    test(R(1)/2,t)
    test(R(9)/4,t)
angle=( (pi*c).sinh()/(pi*r).cosh() ).atan()*180/pi
raw=deg(test(R(9)/4,c))
need(raw.overlaps(angle) and abs(angle-45)<R("1e-7") and abs(raw-45)<R("0.001"),"phase")
early=((pi*12).sinh()/(pi*r).cosh()).atan()
need(early<R("1e-70"),"small phase")
out=dict(spectral_center=source["center"],critical_phase_degrees=0,early_bound_radians=early.str(14),
         off_axis_degrees=angle.str(15),direct_gamma_degrees=raw.str(14),
         sideband_fraction=(1/(pi*r).cosh()).str(12))
save("picard",out)
print(out)
