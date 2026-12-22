"""Acquire spatial records, independently check, then score against class.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error gate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: rejection by a second cusp on primitive twists
OFF-FRAME: theory with supplied character and old family, held-out primitive sources
"""
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from flint import arb,acb,ctx

from gate import require,verdict,envelope
from spectrum import M,level_two,outside

L = Path("../blind_projection")
OBS = Path("../blind_cusps/observer.py")
sys.path.insert(0,str(L.resolve()))
import waves

S = 10**12


def pin(path,digest):
    data = Path(path).read_bytes()
    require(sha256(data).hexdigest()==digest,str(path))
    return data


def integer(x):
    return int(x.lower().floor().unique_fmpz())


def box(x):
    return [integer(x*S),-integer(-x*S)]


def tick(x):
    v = x*10**14
    n = int((v+arb(1)/2).floor().unique_fmpz())
    require(abs(v-n)<1,"profile tick")
    return n


def identify(sensor):
    x = [arb(4096)*2**j for j in range(3)]
    v = [sensor(acb(0,y)) for y in x+[1/a for a in x]]
    logs = [tick(abs(t).log()) for t in v]
    with subprocess.Popen([sys.executable,"-B","-I","-S","-O","-W","error",str(OBS)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,env={},text=True) as p:
        def send(msg):
            print(*msg,file=p.stdin,flush=True)
            return list(map(int,p.stdout.readline().split()))
        scale,k,i = send([4096]+logs)
        z = v[i]/abs(v[i])
        phase = send([tick(z.real),tick(z.imag)])
        require(p.wait(timeout=5)==0 and scale==16,"observer")
    return k,logs+[i]+phase


def read(sensor,k):
    # The only information given to the rejection rule is the observed interval.
    m = k//2
    y = m*arb(2).log()/(2*arb.pi())
    scale = 2**(m+1)/(2*y)**k
    z = acb(arb(1)/4,1/(4*y))
    value = sensor(z)
    require(value.real.contains(0),"quarter symmetry")
    control = sensor(acb(0,z.imag))
    require(control.imag.contains(0) and abs(control.imag*scale)<arb("1e-15"),"control")
    val = value.imag*scale-1
    interval = box(val)
    require(interval[1]-interval[0]<=2,"width")
    decision = verdict([F(t,S) for t in interval])
    require(decision is not None,"ambiguous")
    return decision,interval,val


def independent(c,m,w):
    # D(z) = f(z) + a*f(2z) + b*f(4z)
    a,b = (w*2**(m+1),0) if w else (-2*c[2],2**(2*m+1))
    t = arb(2)**(-m)
    v = arb(0)
    for n in range(M,1,-1):
        term = c[n]
        if n%2==0:
            term += a*c[n//2]
        if n%4==0:
            term += b*c[n//4]
        v = (v+term)*t
    ratio = t*(arb(M+2)/(M+1))**(m+1)
    require(ratio<1,"ratio")
    fee = 4*(M+1)**(m+1)*t**M/(1-ratio)
    return v+arb(0,fee.upper())


def paths(z,r,panel,Q):
    eps = arb(2)**(-panel["prices"]["active"]["sufficient"])
    def walk(node):
        if isinstance(node,int):
            return [node]
        a,b,t,left,right = node
        gap = (a*z.real+b*z.imag-arb(t)/(2*Q))/arb(a*a+b*b).sqrt()
        if abs(gap)+r<eps:
            return walk(left)+walk(right)
        if abs(gap)>eps+r:
            return walk(right if gap>0 else left)
        return None
    return walk(panel["policy"])


def acquisition(d,panel,common,Q):
    k = 12*d
    terms = waves.weights(d)
    old = []
    cases = []
    for v,c in waves.forms(d):
        cases.append((0,lambda z,v=v:waves.cusp(v,16,z),c))
    for w,v,c in outside(d):
        def sensor(z,v=v):
            return (level_two(v,z+arb(1)/4)-level_two(v,z+arb(3)/4))/acb(0,2)
        cases.append((w,sensor,c))
    require(len(cases)==2*d-1,"coverage")
    records = []
    for w,sensor,c in cases:
        weight,profile = identify(sensor)
        require(weight==k and profile==common,"profile drift")
        decision,interval,reading = read(sensor,weight)
        prediction = independent(c,k//2,w)
        leading = (arb(3)*w/2 if w else -c[2]/2**(k//2))
        fee = envelope(k//2)
        require(reading.overlaps(prediction) and abs(reading-prediction)<arb("1e-20"),
                "spatial vs Fourier")
        require(abs(reading-leading)<arb(fee.numerator)/fee.denominator,"tail")
        require(decision==w,"wrong rejection or sign")
        z,r = waves.gas(c,16,terms)
        options = paths(z,r,panel,Q)
        if w==0:
            require(options is not None and len(options)==1,"in-family path")
            i = options[0]
            require(abs(c[2]*2**180-panel["roots"][i])<2,"old label")
            old.append((i,z))
        records.append(dict(sign=w,reading=interval,leading=box(leading),decision=decision,
                            paths=options,gas=[box(z.real),box(z.imag)]))
    require(sorted(i for i,_ in old)==list(range(d)),"catalogue")
    return dict(k=k,common=common,bits=panel["prices"]["active"]["sufficient"],rows=records)


def run():
    ctx.prec,ctx.threads = 1536,1
    pin("gate.py","5823cb27fe60acc4d3cb92e20b35253845a185111594a4aa40a68c1c3ab231e4")
    pin("PLAN.md","239f8c139f7c07647f62d7680d2c49e50d033ce884964739fbfceafbb9b19aeb")
    pin(OBS,"4e7dd4aa971c98f604d535a8f0180e617138bf892e554444b8c15500b8b88169")
    pin(L/"waves.py","c5126756eec8f17fb24e4322b16abaa65e2b4644252c73b4157f4e5b23d64eb8")
    trees = json.loads(pin(L/"trees.json","9a471020b1d078ed4435e0705100a3d5719c520985b5e4716ac58c45e61969cf"))
    prev = json.loads(pin(L/"results.json","73504464b3cffe18a40ced34477977ce97509f73f42d42adf49eff0f4fe2c00e"))
    rows = []
    for p,b in zip(trees["panels"],prev["panels"],strict=True):
        if p["N"]!=16:
            continue
        require(p["weight"]==b["k"] and b["N"]==16,"alignment")
        rows.append(acquisition(b["k"]//12,p,b["common"],trees["scale"]))
    return dict(scale=S,gas_radius_denominator=M*M,panels=rows)


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = run()
    if sys.argv[1:]:
        require(data==json.loads(Path("readings.json").read_bytes()),"drift")
        print("60 spatial and gas records replayed")
    else:
        with Path("readings.json").open("x") as out:
            print(json.dumps(data,indent=1),file=out)
