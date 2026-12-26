"""Generate the reflected magnitude from the original spatial lattice bank.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
"""
from verify import spatial
from core import *
from flint import acb as C,arb as R,ctx
ctx.prec=200


def emit():
    table=old()
    shells=spatial(table,N)
    raw=[]
    for n in range(1,N+1):
        a=b=0
        for F,u,v in shells.get(n,[]):
            j=table[F]
            if F[0]==1:
                a+=1
            elif j==0:
                a+=2
            elif j==1:
                b+=1
            else:
                a-=1
                b-=1
        raw.append([a,b])
    w=C("-2.5","1.25")
    alpha=2*R.pi()/R(D).sqrt()
    val=C(0)
    for n,S in shells.items():
        x=C(n*alpha)
        c=sum((2*R.pi()*table[F]/5).cos()*(1 if F[0]==1 else 2) for F,u,v in S)
        val+=c*(x**(-w)*x.gamma_upper(w)+x**(w-1)*x.gamma_upper(1-w))
    need((N+1)*alpha>5,"tail")
    radius=3*(-(N+1)*alpha).exp()/(alpha*(1-(-alpha).exp()))
    b=R(0,radius.upper())
    intensity=abs((val+C(b,b))*alpha**w/w.gamma())
    center=int((intensity.mid()+R(1)/2).floor().unique_fmpz())
    need(abs(intensity-center)<R(center)/10000,"measurement")
    save("signal",dict(coefficients=raw,center=center))
    print(center,"relative uncertainty 1/10000")


if __name__=="__main__":
    emit()
