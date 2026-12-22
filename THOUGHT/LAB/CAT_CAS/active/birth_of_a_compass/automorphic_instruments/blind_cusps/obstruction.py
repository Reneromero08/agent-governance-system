"""What a cusp law determines, and a pair it cannot identify.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind transfer to holomorphic cusp forms
OFF-FRAME: theory with supplied leading cusp model, normalization and two candidate transports
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from flint import arb,ctx

from grade import expansion,PIN
from run import request,PINS
from source import need,quant


def checks():
    raw = Path("predictions.json").read_bytes()
    need(sha256(raw).hexdigest()==PIN,"transcript")
    data = json.loads(raw)["records"]
    ids = Counter(tuple(r["logs"]) for r in data)
    bit = {(*r["logs"],int(r["unit"][1]>0)) for r in data}
    need(Counter(ids.values())=={1:18,2:12} and len(bit)==42,"partition")
    # On every original site X/q^2 >= 4096/169, with q <= 13.
    # Divide away the leading exponential. Bound sum from n=2 by ratio.
    decay = (-2*arb.pi()*4096/169).exp()
    remainder = 2**14*decay/(1-(arb(3)/2)**14*decay)
    need(remainder<arb("1e-60"),"asymptotic")
    # A = Delta E4^3, B = Delta^2. T2 in coordinates (a1,a2).
    # T2 row 1 gives a2, row 2 gives a4 + 2^23 a1.
    a = expansion(24)
    delta = expansion(12)
    b = [sum(delta[i]*delta[n-i] for i in range(n+1)) for n in range(5)]
    need((a[1],b[1],b[2])==(1,0,1),"basis")
    trace = b[4]
    det = a[2]*b[4]-a[4]-2**23
    need((trace,det)==(1080,-20468736),"T2")
    center = trace//2
    rad = arb(center**2-det).sqrt()
    roots = [center-rad,center+rad]
    need(roots[0]<-4000 and roots[1]>5000,"separation")
    # Simultaneously enclose both possible forms at all six sites.
    logerr = arb(0,arb("1e-59"))
    high,low = [],[]
    for x in (4096,8192,16384):
        leading = -2*arb.pi()*x
        high.append(quant(leading+logerr))
        low.append(quant(leading+24*arb(x).log()+logerr))
    obs = "observer.py"
    need(sha256(Path(obs).read_bytes()).hexdigest()==PINS[obs],"observer")
    with subprocess.Popen([sys.executable,"-I","-S","-B","-O","-W","error",obs],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,env={},text=True) as p:
        first = request(p,[4096]+high+low)
        second = request(p,[10**14,0])
        need(p.wait(timeout=5)==0 and first==[1,24,3] and second==[10**14,0,1],"observer")
    # Spatial residual divided by exp(-16 pi) and gas residual times 2^64.
    t = (-8*arb.pi()).exp()
    spatial = 3**14*t/(1-(arb(4)/3)**14*t)
    gas = arb(2)**64/3**50*(1+arb(3)/49)
    need(spatial<arb("0.0001") and gas<arb("0.0001"),"residual tails")
    need(3999*t*t>arb("1e-19") and arb(3999)/2**64>arb("1e-16"),"precision")
    return dict(singletons=18,pairs=12,classes_with_sign=len(bit),
                quadratic=[1,-trace,det],common_logs=high+low,first=first,second=second,
                spatial_and_gas_signs=[-1,1],rescaled_tail_below="0.0001")


if __name__=="__main__":
    ctx.prec,ctx.threads = 384,1
    need(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = checks()
    if sys.argv[1:]:
        need(data==json.loads(Path("obstruction.json").read_bytes()),"obstruction drift")
        print("Partitions and dimension-two obstruction verified")
    else:
        with Path("obstruction.json").open("x") as out:
            print(json.dumps(data,indent=1),file=out)
