"""Score the pinned spatial instruments without passing labels to the sensor.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error learn.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a deleted local trace from calibrated wave returns
OFF-FRAME: theory with supplied Hecke recurrence, dilation and inversion grammar
"""
import json
from hashlib import sha256
from pathlib import Path
import sys
from flint import acb,arb,ctx,fmpq
from calibrate import masks,phases,twist,require
from spaces import prime_forms,wave,forms


PIN = "e1948b844d6bb72cf1c7c68809cafa0d1129c9932b4ff223ffb88eb1c8730029"


def sensor(inst,k,F,z):
    p,b,q = inst["p"],inst["fold"],inst["q"]
    root = acb(arb(2)/inst["order"]).exp_pi_i()
    moves = [(arb(j)/q,sum(c*root**i for i,c in enumerate(poly))/q)
             for j,poly in inst["shifts"]]
    calls = 0

    def H(t):
        nonlocal calls
        calls += len(moves)
        return sum(v*F(t+dx) for dx,v in moves)

    h = H(z)
    require(abs(h)>0,"singular site")
    value = acb(0)
    amp = arb(0)
    for j in range(p*b):
        t = (z+arb(j)/p)/b
        w = (p-1 if j%p==0 else -1)/(p*b*arb(b)**(k//2))
        w *= (inst["scale"]*t*t)**(-k//2)
        value += w*H(-1/(inst["scale"]*t))
        amp += abs(w)
    ratio = value/h
    A = sum(abs(v) for _,v in moves)
    eps = abs(h)/(A*(64*(amp+abs(ratio))+1))
    bits = 0
    while not arb(2)**(-bits)<eps:
        bits += 1
        require(bits<=512,"precision")
    cut = arb(inst["cut_milli"])/1000
    margin = arb(1)/64
    result = ("outside" if abs(ratio)-margin>cut else
              "compatible" if abs(ratio)+margin<cut else "unresolved")
    return ratio,result,bits,calls


def gridpoint(x):
    i = int((x*10**26+arb(1)/2).floor().unique_fmpz())
    require(abs(x-i/arb(10)**26)<arb("1e-26"),"output rounding")
    return i


def run():
    ctx.prec,ctx.threads = 1536,1
    packet = Path("instruments.json").read_bytes()
    require(sha256(packet).hexdigest()==PIN,"pin")
    plans = json.loads(packet)
    for inst,mask in zip(plans,masks,strict=True):
        require(inst["q"]==len(mask) and inst["mask"]==
                [[int(phases[c].real.mid().unique_fmpz()),int(phases[c].imag.mid().unique_fmpz())]
                 for c in mask],"mask")
        p = inst["p"]
        require(inst["scale"]==p*p and inst["fold"]==p and
                inst["slope"]==str(fmpq(1-p,p)),"return law")
    require([i["quarter_alone"] for i in plans]==[False]*4+[True],"quarter control")
    sources = {}
    for k in (24,36):
        sources[k,1] = [(0,v,c) for v,c in forms(k//12)]
        for p in (2,3,5):
            sources[k,p] = list(prime_forms(p,k))
    ctx.prec = 512
    sites = [acb(arb(1)/17,1),acb(-arb(1)/11,arb(3)/2)]
    out = []
    for index,(inst,mask) in enumerate(zip(plans,masks,strict=True)):
        p = inst["p"]
        for k in (24,36):
            for level in (1,p):
                for j,(w,v,c) in enumerate(sources[k,level]):
                    F = twist(lambda z:wave(v,level,z),mask)
                    readings = [sensor(inst,k,F,z) for z in sites]
                    expected = (arb(w)*(p*p-1)/(p*p) if w else
                                (1-p)*c[p]/p**(1+k//2))
                    require(readings[0][0].overlaps(readings[1][0]),"site mismatch")
                    stored = []
                    for ratio,result,bits,calls in readings:
                        require(ratio.overlaps(acb(expected)) and
                                abs(ratio-expected)<arb("1e-20"),"return")
                        require(result==("outside" if w else "compatible"),"threshold")
                        if w:
                            require(w*ratio.real>arb(1)/64 and
                                    abs(ratio+expected)>arb(1)/32,"wrong sign")
                        else:
                            recovered = ratio*p/(1-p)
                            require(abs(recovered-c[p]/p**(k//2))<arb("1e-20"),"local trace")
                        require(calls==(p*p+1)*inst["minimum"],"calls")
                        stored.append(dict(real=gridpoint(ratio.real),imag=gridpoint(ratio.imag),
                                           decision=result,bits=bits,calls=calls))
                    out.append(dict(mask=index,k=k,level=level,line=j,sign=w,sites=stored))
    require(len(out)==75 and sum(bool(x["sign"]) for x in out)==50,"coverage")
    return dict(pin=PIN,scale=10**26,rows=out)


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = run()
    if sys.argv[1:]:
        require(data==json.loads(Path("results.json").read_bytes()),"score drift")
    else:
        with Path("results.json").open("x") as out:
            print(json.dumps(data,indent=1),file=out)
    print("25 compatible, 50 excluded, 150 ratios and 100 outside signs checked")
