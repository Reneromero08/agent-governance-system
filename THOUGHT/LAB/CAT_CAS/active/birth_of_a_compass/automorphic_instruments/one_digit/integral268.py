"""A second exclusion proof. No Bessel evaluation or r-monotonicity calls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state
"""
from fractions import Fraction as F
from flint import arb, ctx
from boundary260 import coefficients_at_origin
from frame257 import ball
from grade254 import load
from peel227 import need,mode,save,encoded

T=10**43


def minor(x,a,b):
    # Shift by i asin(r/x). Bound the positive central contribution
    # and the entire opposite-sign tail, uniformly for a <= r <= b.
    need(x>b,"Real saddle")
    low=(x*x-b*b).sqrt()
    high=(x*x-a*a).sqrt()
    h=arb(1)/8
    t=arb(3)/10
    need(b*(t.sinh()-t)<1,"Nonnegative middle")
    core=h*(-high*(h.cosh()-1)).exp()*(1-(b*(h.sinh()-h))**2/2)
    leakage=(-low*t*t/2).exp()/(low*t)
    need(core>leakage,"Central mass")
    return (-low-b*(b/x).asin()).exp()*(core-leakage)


def major(x,a):
    d=(a/x).asin() if x>a else arb(1)
    w=x*d.cos()
    return (-w-d*a).exp()*(arb.pi()/(2*w)).sqrt()


def run():
    ctx.prec,ctx.threads=320,1
    c={m:v for m,v in coefficients_at_origin()[0].items() if m<=2312}
    need({str(m):str(v) for m,v in c.items()}==load("invert268.json")["prefix"],"Input")
    need({m for m,v in c.items() if m<200}=={5,20,80,125} and
         c[125]>2 and c[80]==1,"Positive terms")
    q=arb(2)*arb.pi()
    R=arb(48)
    # Upper integral for all integer m >= 2313, start at 48^2.
    omitted=2*10**6*T*R**71*(-q*R).exp()/(125**32*(q-71/R))
    need(0<omitted and omitted<1,"Tail payment")
    rows=[]
    for a in range(28,51):
        plus=arb(0)
        minus=arb(0)
        for m,v in c.items():
            x=q*arb(m).sqrt()
            scale=T*abs(ball(v))*(arb(m)/125)**32
            if m in (80,125):
                plus+=scale*minor(x,a,a+1)
            else:
                minus+=scale*major(x,a)
        credit=int(plus.lower().floor().unique_fmpz())
        cost=int(minus.upper().ceil().unique_fmpz())
        rows.append(dict(start=a,credit=credit,cost=cost,remaining=credit-cost-1))
    return dict(unit=T,tail=1,rows=rows,least=min(w["remaining"] for w in rows),
                covered=sum(w["remaining"]>0 for w in rows))


if __name__=="__main__":
    data=run()
    print(data["covered"],data["least"],data["rows"][-1])
    save("integral268.json",encoded(data),mode())
