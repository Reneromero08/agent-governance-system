"""Enclose the constants in the sampling and noise calculation.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from design import N,S,check,save
from flint import arb as R,ctx
ctx.prec,ctx.threads=192,1
L=11*(N+1)
J=12*L*40
SIG=R(5)/4
EPS=R(2)**-32
BIAS=R(2)/10**20
JOINT=R(53)/10**11


def budgets():
    pi=R.pi()
    clipped=4*(-R(72)).exp()/(12*(2*pi).sqrt())
    replica=4*(-R(L)**2*(80*pi-230)**2/2).exp()
    check(clipped+replica<R(1)/10**30,"kernel floor")
    off=(-R(121)/2).exp()+clipped+replica
    check(off<R(1)/10**25,"spacing")
    tail=101**2*(-230*R(24)/100).exp()
    check(tail+25*off<BIAS,"ideal response")
    zeta=1+R(2)**(-2*SIG)+R(3)**(-2*SIG)+R(3)**(1-2*SIG)/(2*SIG-1)
    check((2*pi).sqrt()*(1/(2*R(L)**2)).exp()<6 and zeta<R(7)/5,"RMS factors")
    energy=zeta**4+6*R(3)**4/L+625*(clipped+replica)
    amplitude=energy.sqrt()+tail
    sensor=(1+amplitude**2).sqrt()
    check(sensor<R(9)/4,"weighted RMS")
    total=(1+(N-1)*off).sqrt()*EPS*sensor+R(N).sqrt()*(BIAS+R(1)/(2*S))
    check(total<JOINT,"joint error")
    # With step 2*pi/log(2), powers of two have integral phase in turns.
    coarse=[n for n in range(1,9) if n & (n-1)==0]
    check(coarse==[1,2,4,8] and all(2**(n.bit_length()-1)==n for n in coarse),"alias")
    return dict(N=N,heights_nonnegative=J+1,span=J//40,L=L,
                digits=44,sample_step="1/40",nuisance_per_channel="2e-20",
                joint_error="5.3e-10",rms_factor="9/4",coarse_alias=coarse)


if __name__=="__main__":
    result=budgets()
    save("window",result)
    print(result)
