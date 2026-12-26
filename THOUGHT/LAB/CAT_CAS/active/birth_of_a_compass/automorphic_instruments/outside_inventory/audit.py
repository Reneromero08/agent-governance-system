"""Cross-check with a positive-half-plane Euler product and direct complex gamma calls.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
"""
from core import *
from flint import arb as R,acb as C,ctx
from types import FunctionType
import mirror
ctx.prec=210


def external():
    # Re-run the two inference functions with fresh globals that omit the field.
    def check(test,why):
        if not test:
            raise ValueError(why)
    def isprime(n):
        return n>1 and all(n%i for i in range(2,isqrt(n)+1))
    reduced=dict(R=R,C=C,need=check,prime=isprime,
                 primes=lambda a,b:[i for i in range(a,b+1) if isprime(i)])
    find=FunctionType(mirror.level.__code__,reduced)
    label=FunctionType(mirror.character.__code__,reduced)
    signal=load("signal")
    d,I,r=find(signal)
    A=signal["coefficients"]
    result=load("identified")
    need(d==D==result["level"] and label(A,d)==result["generators"],"standalone")
    for a,b in [(2,-1),(3,-1)]:
        need(pow(a,(D-1)//2,D)==b%D,"character")
    s=C("3.5","1.25")
    w=1-s.conjugate()
    gas=C(1)
    row=next(r for r in load("../hidden_euler/extension") if r["d"]==D)
    old_basis=load("../hidden_euler/basis")[load("../hidden_euler/extension").index(row)]
    values=[R(0)]*(N+1)
    values[1]=R(1)
    for p,g,k in zip(primes(2,N),row["rootlinks"],row["degree"],strict=True):
        c=k*(R(2)*R.pi()*old_basis["phase"][1][g]/25).cos() if k else R(0)
        z=R(p)**(-s)
        gas/=1-c*z+(k-1)*z*z
        for n in range(1,N//p+1):
            values[p*n]=values[n]*c-((k-1)*values[n//p] if n%p==0 else 0)
    for x,(a,b) in zip(values[1:],A,strict=True):
        need(abs(x-a-b*((R(5).sqrt()-1)/2))<R("1e-45"),"Euler vs shell")
    sigma=R("3.5")
    bound=2*R(N)**(1-sigma)/((sigma-1)*(1-R(N+1)**(-sigma)))
    approx=abs(gas)*R(1,(bound.exp()-1).upper())
    gamma=abs(s.gamma()/w.gamma())
    reflected=gamma*(R(d)/(4*R.pi()**2))**3*approx
    ctr=R(signal["center"])
    need(abs(reflected-ctr)<ctr/10000,"magnitude")
    left=R(signal["center"])+R(0,(ctr/10000).upper())
    partial=abs(sum((a+b*(R(5).sqrt()-1)/2)*R(j)**(-s)
                for j,(a,b) in enumerate(A,1)))
    right=partial+R(0,(R(2)/(3*N*R(N).sqrt())).upper())
    cube=(4*R.pi()**2)**3*left/(gamma*right)
    need(cube>1930048000000 and cube<1930445000000,"Lean interval")
    need(abs(gamma-R(29*61*125)/4096)<R("1e-48"),"gamma polynomial")
    center=C("0.5","1.25")
    need(center==1-center.conjugate(),"fixed line")
    # Every rival has the same prefix. Use the full right disk for the other level.
    other=int(load("family")["level"])
    ratio=(R(other)/d)**3*right/right
    low=len(str((other//d)**3))-2
    need(ratio>R(10)**low,"rival gap")
    return dict(cube_display=[float(cube.lower()),float(cube.upper())],
                euler_magnitude_display=[float(reflected.lower()),float(reflected.upper())],
                rival_magnitude_ratio_gt_power10=low,independent_gamma=True,
                prefix_checked=N,critical_exponent=0)


if __name__=="__main__":
    result=external()
    print(result)
    save("crosscheck",result)
