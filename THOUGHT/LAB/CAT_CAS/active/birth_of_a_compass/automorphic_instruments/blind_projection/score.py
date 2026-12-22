"""Acquire waves and execute only precommitted binary policies.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error plan.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-bit transfer on higher-dimensional Hecke spaces
OFF-FRAME: theory using supplied family, algebra and gas access
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from flint import ctx,arb,acb
from waves import forms,cusp,weights,gas,twist,check
from predict import sealed

OBS = Path("../blind_cusps/observer.py")
HOLD = "394f2892992afe3b76f7c906b4f8cc965c60490a207e3ba14a46eda3a145ce73"


def tick(v):
    t = v*10**14
    n = int((t+arb(1)/2).floor().unique_fmpz())
    check(abs(t-n)<1,"cusp tick")
    return n


def identify(w,N):
    x = [arb(4096)*2**j for j in range(3)]
    v = [cusp(w,N,acb(0,y)) for y in x+[1/a for a in x]]
    logs = [tick(abs(t).log()) for t in v]
    with subprocess.Popen([sys.executable,"-B","-I","-S","-O","-W","error",str(OBS)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,env={},text=True) as p:
        def send(msg):
            print(*msg,file=p.stdin,flush=True)
            return list(map(int,p.stdout.readline().split()))
        scale,k,i = send([4096]+logs)
        z = v[i]/abs(v[i])
        phase = send([tick(z.real),tick(z.imag)])
        check(p.wait(timeout=5)==0 and phase==[10**14*(1 if N==1 else -1),0,1],"phase")
    return (k,scale),logs+[i]+phase


def route(z,error,panel,Q):
    b = panel["prices"]["active"]["sufficient"]
    check(b is not None,"unresolved precision")
    eps = arb(1)/2**b
    policy = panel["policy"]
    path = ""
    slacks = []
    while isinstance(policy,list):
        a,c,t,left,right = policy
        gap = (a*z.real+c*z.imag-arb(t)/(2*Q))/arb(a*a+c*c).sqrt()
        margin = abs(gap)-error-eps
        check(margin>0,"unforced bit")
        slacks.append(int((margin*Q).lower().floor().unique_fmpz()))
        path += "1" if gap>0 else "0"
        policy = right if gap>0 else left
    return policy,path,min(slacks)


def evaluate():
    ctx.prec,ctx.threads = 768,1
    check(sha256(OBS.read_bytes()).hexdigest()=="4e7dd4aa971c98f604d535a8f0180e617138bf892e554444b8c15500b8b88169","observer")
    raw = Path("held.json").read_bytes()
    check(sha256(raw).hexdigest()==HOLD,"holdout drift")
    held = json.loads(raw)
    plans = sealed()
    Q = plans["scale"]
    lookup = {(p["weight"],p["N"]):(p,pred)
              for p,pred in zip(plans["panels"],held["rows"],strict=True)}
    records = []
    for d in range(3,9):
        alts = list(forms(d))
        terms = weights(d)
        for N in (1,16):
            common = None
            results = []
            for w,coeff in alts:
                key,profile = identify(w,N)
                check(key==(12*d,N) and (common is None or profile==common),"cusp transfer")
                common = profile
                panel,prediction = lookup[key]
                z,error = gas(coeff,N,terms)
                # No witness label enters the call. Guard the whole closed
                # measurement-error interval at each node, including extremes.
                i,path,slack = route(z,error,panel,Q)
                check(len(path)<=(d-1).bit_length(),"depth")
                # Grade after the final bit using T3's independent a_2.
                matches = [j for j,t in enumerate(panel["roots"])
                           if abs(coeff[2]*2**180-t)<2]
                check(matches==[i],"identity or wrong sibling")
                check(abs(z-acb(*panel["centers"][i])/Q)+error<arb(panel["radius"])/Q,
                      "independent Dirichlet disk containment")
                a = twist(N,131)*coeff[131]/arb(131)**(arb(12*d-1)/2)
                check(abs(a*held["scale"]-prediction[i])<held["radius"],"prime 131")
                results.append(dict(label=i,bits=path,slack=slack))
            check(sorted(row["label"] for row in results)==list(range(d)),"missing branch")
            records.append(dict(k=12*d,N=N,common=common,results=results))
    return dict(holdout=HOLD,scale=Q,panels=records)


if __name__=="__main__":
    check(sys.argv[1:] in ([],["--check"]),"usage [--check]")
    data = evaluate()
    if sys.argv[1:]:
        check(data==json.loads(Path("results.json").read_bytes()),"score drift")
        print("66 complete transcripts and withheld arithmetic verified")
    else:
        with Path("results.json").open("x") as out:
            print(json.dumps(data,indent=1),file=out)
