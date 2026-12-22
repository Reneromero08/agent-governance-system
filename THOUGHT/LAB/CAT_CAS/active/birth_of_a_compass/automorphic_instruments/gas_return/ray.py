"""Post-test measurement restricted to one coefficient class at a time.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: observe dual coefficients from a finite complex gas panel
OFF-FRAME: theory with supplied weight, single prime mask and two local types
"""
import sys
import json
from hashlib import sha256
from flint import acb,arb,ctx
from read import need,dual,demodulate,J


def erased(x,err):
    found = []
    for p in range(2,22):
        if any(p%i==0 for i in range(2,p)):
            continue
        # Only ask whether zero is forced. No character enumeration.
        a,b = x[p]*p**24,x[p*p]*p**48
        fee = p*err*p**24*(2*abs(a)+err*p**24+p**24)
        if fee<arb(1)/10 and abs(p*(a*a-b))<=fee:
            found.append(p)
    need(len(found)==1,"missing prime")
    return found[0]


def classify(k,x,err):
    p = erased(x,err)
    entries = []
    for r in range(1,p):
        row = [acb(0)]*p
        row[r] = acb(p-1)
        v,d,disk = dual(k,p,p,x,err,row)
        if r==1:
            choices = [w for w in (-1,1) if abs(v-w*(arb(p*p-1)/(p*p)))<=d]
            if abs(v)<=2*(p-1)/(p*arb(p).sqrt())+d:
                choices.append(0)
            verdict = choices[0] if len(choices)==1 and d<arb(1)/512 else "unresolved"
        entries.append(disk)
    return dict(p=p,k=k,first=verdict,classes=entries)


def guard(event,args):
    if event in ("open","subprocess.Popen","socket.connect"):
        raise PermissionError(event)


if __name__=="__main__":
    ctx.prec,ctx.threads = 352,1
    sys.addaudithook(guard)
    digest = sha256()
    inputs = []
    for line in sys.stdin.buffer:
        digest.update(line)
        k,vs = json.loads(line)
        need(len(vs)==2*J-1,"record")
        inputs.append((k,vs))
    coeffs,error = demodulate(inputs)
    report = [classify(k,c,error) for (k,_),c in zip(inputs,coeffs,strict=True)]
    print(json.dumps(dict(digest=digest.hexdigest(),answers=report)))
