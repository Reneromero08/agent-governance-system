"""Bracket the worst-case depth as a function of boundary clearance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh margin260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
from flint import ctx,arb,acb
from frame257 import ball
from boundary260 import build,coefficients_at_origin,X,Y,R,Q,BASE,ticks
from posterior260 import E,PRICE,N
from grade254 import load,check
from theory194 import proof
from peel227 import need,lock,save,mode,digest,encoded

SRC = ("margin260.py","CompassMargin.lean","boundary260.py","boundary260.json",
       "tight260.py","tight260.json","posterior260.py","thin258.json","thin258.py",
       "grade254.py","test260.json","theory194.py","verify188.py","frame257.py")
LAWS = tuple("perp growth offset linear overlap depth clear automatic price".split())
LOW = 3696000000
HIGH = 92000000000
MAXIMUM = F(1,100000)


def quote(m):
    # Real bounded-error log readings, no finite tape format assumption.
    m = F(m)
    need(0<m<=MAXIMUM,"Clearance outside the certified range")
    def minimum(k):
        b = 0
        while k*BASE>=m*2**b:
            b += 1
        return b
    low,high,automatic = map(minimum,(LOW,HIGH,2*HIGH))
    need(low<=high<=low+5 and automatic==high+1,"Price bracket")
    return dict(lower=low,upper=high,unpromised=automatic,sites=N,
                precision_units=N*high,communication=0)


def necessary():
    ctx.prec,ctx.threads = 192,1
    center,freq,_,_,_ = build()
    ref = load("boundary260.json")
    need(ref["primes"][1]==Q==4549 and ref["indent"]["common"]==5,"Base pair")
    derivative = -sum(freq[m]*c for m,c in center.items())
    change = -ball(coefficients_at_origin()[1][Q])*(-acb(ball(X),ball(Y))*freq[Q]).exp()
    direction = change/derivative
    alpha,beta = direction.real,abs(direction.imag)
    sensor = abs(change)*(-freq[Q]*ball(7-X)).exp()
    amplitude = abs(change)
    motion = amplitude*freq[Q]*(freq[Q]*ball(2*R)).exp()
    need(alpha>arb(65)/100 and beta<arb(11)/100 and abs(direction)<1
         and abs(derivative)>arb(278)/100,"Normal speed")
    # The common indented contour was proved with the two-prime
    # variation. Check that its allowance dominates this new direction.
    d = MAXIMUM/F(168,100)
    stats = ref["stats"]
    need(d<=BASE and abs(center[Q]/change)+ball(d)<2 and
         ball(d)*amplitude*PRICE<ref["indent"]["variation"][0] and
         ref["indent"]["margin"]>MAXIMUM*PRICE,"Common exterior")
    curvature = F(stats["curvature"][1],PRICE)
    need(ball(R*curvature)+ball(d)*motion<arb(65)/100 and
         F(stats["nonconstant"][1],PRICE)<F(8,1000) and
         ball(d)*sensor<arb(1)/1000,"Taylor and sensor segment")
    need(65**2+270**2<278**2 and 270*65-65*11>16800,"Vertical clearance")
    need(sensor*2200000000<arb(99)/100 and LOW*100==168*2200000000,
         "Sensor radius")
    return dict(prime=Q,real=ticks(alpha),lateral=ticks(beta),derivative=ticks(abs(derivative)),
                sensor_at_scale_24=ticks(sensor*PRICE),motion=ticks(motion),max_shift=str(d))


def sufficient():
    tight = load("tight260.json")
    rate = tight["rate"]
    design = load("thin258.json")["design"]
    need(tight["unit"]==PRICE and rate["steps"]==16 and N==design["sites"] and
         0<F(design["rate"])<1,"Frame")
    # After enough clipped iterations, the earlier errors are <= eps*v.
    # The last 16 exact mathematical steps have no numerical residual.
    K = F(rate["projection"],PRICE)/E+F(rate["dynamics"])
    need(K<91*10**9 and HIGH==92*10**9 and HIGH<32*LOW,"Extra precision")
    return dict(exact_upper=str(K),numerical_room=10**9)


def run():
    for f in SRC:
        if f.endswith(".json"):
            check(load(f).get("inputs",{}))
    pair,upper = necessary(),sufficient()
    offers = {}
    rho = F(load("thin258.json")["design"]["rate"])
    for j in (5,6,7,8,10,12,16,24):
        m = F(1,10**j)
        offer = quote(m)
        k = 0
        while rho**k>BASE/(2**offer["upper"]*100000):
            k += 1
        offers[str(m)] = dict(**offer,iterations=k+16)
        print(str(m),offer["lower"],offer["upper"],offer["unpromised"],flush=True)
    return dict(necessary=pair,sufficient=upper,prices=offers,unit=PRICE,
                max_margin=str(MAXIMUM),low=LOW,high=HIGH,
                lean=proof("CompassMargin",LAWS))


if __name__=="__main__":
    create = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("margin260.json",encoded(dict(inputs=src,**run())),create)
