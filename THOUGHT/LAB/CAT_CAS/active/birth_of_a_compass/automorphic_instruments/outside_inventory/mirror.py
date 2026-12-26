"""Read only exact coefficients in Z[t] and one magnitude with a relative interval.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
"""
from core import guard,load,save,need,prime,primes
from flint import arb as R,acb as C,ctx
ctx.prec=192


def level(signal):
    A=signal["coefficients"]
    M=len(A)
    t=(R(5).sqrt()-1)/2
    s=C("3.5","1.25")
    z=sum((a+b*t)*R(n)**(-s) for n,(a,b) in enumerate(A,1))
    tail=R(2)/(3*M*R(M).sqrt())
    right=abs(z)+R(0,tail.upper())
    center=signal["center"]
    left=R(center)+R(0,(R(center)/10000).upper())
    need(right>0 and left>0,"vanishing")
    g=R(1)
    for x in (1,3,5):
        g*=R(x*x)/4+R(25)/16
    interval=(2*R.pi())**2*(left/(right*g)).root(3)
    integer=interval.unique_fmpz()
    need(integer is not None,"ambiguous level")
    return int(integer),[float(interval.lower()),float(interval.upper())],float(right.mid())


def character(A,d):
    need(prime(d),"need general index")
    H={1:1}
    probes=[]
    for p in primes(2,len(A)):
        if p*p>len(A):
            break
        a,b=A[p-1]
        c,e=A[p*p-1]
        det=a*a+b*b-c
        need(det in (-1,1) and 2*a*b-b*b-e==0,"square")
        prior=len(H)
        for x,y in list(H.items()):
            u,v=x*p%d,y*det
            while u not in H:
                H[u]=v
                u,v=u*p%d,v*det
            need(H[u]==v,"inconsistent")
        if len(H)>prior:
            probes.append([p,det,len(H)])
    need(len(H)==d-1 and H[d-1]==-1,"character coverage")
    return probes


if __name__=="__main__":
    guard(["signal"],"identified")
    signal=load("signal")
    d,I,r=level(signal)
    A=signal["coefficients"]
    generators=character(A,d)
    B=(d+1)//12
    need(B<=len(A) and A[0]==[1,0],"Sturm")
    result=dict(level=d,level_range_display=I,gas_display=r,generators=generators,
                sturm=B,known=len(A))
    print(result)
    save("identified",result)
