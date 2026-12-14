"""Replay two explicit three-factor worlds with one extra unmeasured Gaussian prime.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh split_fault228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish equal-energy complex primes using magnitude observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three-factor model with unknown common gain
OFF-FRAME: estimates two labeled real numbers from three observations
"""
from flint import acb,arb,ctx
from peel227 import HERE,digest,encoded,mode,need,save

# Deliberately selected by matching three readings after varying d from 0 to .05.
# Each tuple specifies a, b, d, gain for 2+i, 2-i and 1+i, respectively.
WORLDS = (("1","-1","0","1"),
          ("1.5738517503397218","-1.0324320458987941","0.05","1.0028747133490303"))


def observe(parameters):
    a,b,d,g = map(arb,parameters)
    need(g>0 and all(abs(x)<2 for x in (a,b,d)),"Invalid weights or gain")
    def sample(angle):
        t = angle/arb(5).sqrt().log()
        denominator = acb(1)
        for p,v in ((acb(2,1),a),(acb(2,-1),b),(acb(1,1),d)):
            h = abs(p)
            z = (p.conjugate()/h)**12*(-acb(6,t)*h.log()).exp()
            denominator *= 1-v*z+z*z
        return g/abs(denominator)
    pi = arb.pi()
    return [sample(x) for x in (arb(0),2*pi/3,4*pi/3,pi)]


def run(write):
    ctx.prec = 192
    ctx.threads = 1
    A,B = map(observe,WORLDS)
    e = [abs(b/a-1) for a,b in zip(A,B,strict=True)]
    tol = arb(1)/100000
    need(abs(arb(WORLDS[0][0])-arb(WORLDS[1][0]))>arb(57)/100,"No target gap")
    need(all(x<arb("1e-14") for x in e[:3]),"No shared transcript")
    need(A[3]*(1-tol)>B[3]*(1+tol) and e[3]>arb(18)/10000,"Fourth reading overlaps")
    # Enclose both sets of magnitudes and the relative differences in ticks.
    def unit(x):
        a = x*10**18
        return [int(a.lower().floor().unique_fmpz()),int(a.upper().ceil().unique_fmpz())]
    src = {n:digest((HERE/n).read_bytes()) for n in ("split_fault228.py","split228.json")}
    out = dict(inputs=src,worlds=WORLDS,unit="1e-18",readings=[[unit(x) for x in v] for v in (A,B)],
               relative=[unit(x) for x in e])
    print(out["relative"])
    save("split_fault228.json",encoded(out),write)


if __name__=="__main__":
    run(mode())
