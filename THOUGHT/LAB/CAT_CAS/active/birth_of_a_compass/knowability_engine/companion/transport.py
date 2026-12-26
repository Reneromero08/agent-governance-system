"""Independently count all primitive index-p restrictions at discriminant -23.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import json
from math import isqrt
from pathlib import Path
import sys

from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

HERE = Path(__file__).resolve().parent
PIN = "03aedd579815850d384668c6fefb31a9d6db45fc362cfc7c8372ac109d15e2b0"


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def shells(form, p):
    a,b,c = form
    def q(x,y):
        return a*x*x+b*x*y+c*y*y
    # A primitive restriction uses one non-isotropic projective direction.
    dirs = [(1,r) for r in range(p)]+[(0,1)]
    keep = [(u,v) for u,v in dirs if q(u,v)%p != 0]
    top = max(64,p*p)
    base = [0]*(top+1)
    lift = [0]*(top+1)
    bound = isqrt(2*top)
    for x in range(-bound,bound+1):
        for y in range(0,bound+1):
            if y==0 and x<=0:
                continue
            n = q(x,y)
            if n>top:
                continue
            base[n] += 1
            lift[n] += sum((x*v-y*u)%p==0 for u,v in keep)
    return len(keep),base,lift


def verify(p):
    # Zagier's weight-one theta difference, with both counts halved.
    k,a,b = shells((1,1,6),p)
    l,c,d = shells((2,1,3),p)
    f = [i-j for i,j in zip(a,c,strict=True)]
    g = [i-j for i,j in zip(b,d,strict=True)]
    chi = (1 if -23%8==1 else -1) if p==2 else (
        0 if 23%p==0 else 1 if pow(-23,(p-1)//2,p)==1 else -1)
    require(k==l==p-chi,("lines",p))
    for n in range(1,len(g)):
        expect = f[n] - (f[p]*f[n//p] if n%p==0 else 0)
        if n%(p*p)==0:
            expect += p*f[n//(p*p)]
        require(g[n]==expect,("factor",p,n))
    raw = f[p*p]-f[p]**2
    new = g[p*p]-g[p]**2
    require((raw,new)==(-chi,p-chi),("defect",p))
    return dict(p=p,chi=chi,eigenvalue=f[p],lines=k,base=raw,transferred=new,
                change=new-raw,checked=len(g)-1)


def kernel():
    text = (HERE/"Signature.lean").read_text()
    skeleton,digest = extract_locked_skeleton(text)
    require(digest==PIN and skeleton.count("<PROOF_SLOT:")==4,"drift")
    mutant = text.replace("e+e < 1","e+e <= 1")
    require(not verify_repair_preserves_lock(text,mutant)[0],"mutation")
    result = certify_lean_source(text,original_locked_source=skeleton,timeout_seconds=60)
    require(result.passed and result.status=="lean_kernel_verified",
            (result.audit_errors,result.compiler_output))
    names = result.compiler_output.strip().splitlines()
    require(len(names)==4 and all(n.startswith("'Signature.") for n in names),names)
    return dict(status=result.status,source=result.certificate_sha256,
                pin=PIN,mutation_rejected=True,theorems=names)


if __name__=="__main__":
    rows = [verify(p) for p in (2,3,5,7,11,13,17,19,23,29,31)]
    result = dict(rows=rows,kernel=kernel())
    path = HERE/"transport.json"
    if sys.argv[1:]==["--record"]:
        with path.open("x") as f:
            f.write(json.dumps(result,indent=2)+"\n")
    elif sys.argv[1:]!=["--check"] or json.loads(path.read_text())!=result:
        raise ValueError("transport drift")
    print(result["kernel"]["status"],[(r["p"],r["chi"],r["change"]) for r in rows])
