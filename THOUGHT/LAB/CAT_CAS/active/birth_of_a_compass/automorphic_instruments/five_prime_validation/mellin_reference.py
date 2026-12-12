"""Compute independent analytic zero estimates from the tabulated Fourier expansion.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer of a five-prime fingerprint and external numerical zero comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import subprocess

from cohort import HERE, REFERENCE, record
from inputs import hash_bytes, require
from reference import AGREEMENT, real_literal

REPORT = HERE / "mellin_references.json"
RULES = ((96,32,20,144,16),(144,48,24,176,32))
CODE_NAMES = ("mellin_reference.py","MELLIN_PROTOCOL.md")


def gp_program(row, bits, order, cap, cutoff, divisor):
    r = real_literal(row["r"])
    require(len(row["coefficients"]) == 256, "Wrong reference coefficient packet")
    a = ",".join(real_literal(x) for x in row["coefficients"])
    # Independent continuous integral with PARI's K-Bessel and Gauss tables.
    return f"""default(realbitprecision,{bits}); default(nbthreads,1);
r={r}; a=[{a}]; cap={cap}; cut={cutoff}; mesh={divisor}; m={order};
tab=intnumgaussinit(m);
x=concat(-Vecrev(tab[1]),tab[1]); w=concat(Vecrev(tab[2]),tab[2]);
e=[1,2,4,8,16,cap]; nn=(#e-1)*#x;
radial(y)=exp(Pi*r/2)*sqrt(y)*sum(n=1,min(#a,floor(cut/(2*Pi*y))),n*a[n]*real(besselk(I*r,2*Pi*n*y)));
y=vector(nn,i,my(j=(i-1)\\#x+1,k=(i-1)%#x+1); (e[j]+e[j+1]+(e[j+1]-e[j])*x[k])/2);
b=vector(nn,i,my(j=(i-1)\\#x+1,k=(i-1)%#x+1); (e[j+1]-e[j])*w[k]*radial(y[i])/2);
u=apply(log,y);
Z(t)=sum(j=1,nn,b[j]*sin(t*u[j]));
p=1/1000; vp=Z(p); z=List();
for(k=1,36*mesh,t=k/mesh; vt=Z(t); if(vp*vt<0,listput(z,solve(s=p,t,Z(s)))); if(#z==4,break); p=t; vp=vt);
print("zeros=",Vec(z));
"""


def search(gp, row, rule):
    p = subprocess.run([gp,"-fq","-s","64000000"],input=gp_program(row,*rule),
                       text=True,capture_output=True,timeout=100)
    require(p.returncode == 0 and not p.stderr.strip(), p.stderr.strip())
    output = p.stdout.strip()
    require(output.startswith("zeros="), "Unexpected Mellin output")
    zeros = json.loads(output.removeprefix("zeros="),parse_float=Decimal,parse_int=Decimal)
    require(all(Decimal(".001") <= t <= 36 for t in zeros)
            and all(a < b for a,b in zip(zeros,zeros[1:])), "Invalid Mellin root order")
    return dict(rule=rule,zeros=[str(z) for z in zeros])


def reference_row(gp, raw):
    row = dict(index=raw["index"],row_sha256=raw["row_sha256"],valid=False)
    try:
        first,second = [search(gp,raw,rule) for rule in RULES]
    except (ValueError, subprocess.TimeoutExpired) as exc:
        return dict(**row,error=str(exc))
    row["searches"] = [first,second]
    a,b = first["zeros"],second["zeros"]
    if len(a) == len(b) == 4:
        delta = max(abs(Decimal(t)-Decimal(u)) for t,u in zip(a,b,strict=True))
        row.update(max_mesh_shift=str(delta),valid=delta <= AGREEMENT)
    if row["valid"] and "published" in raw:
        row["published"] = raw["published"]
        row["published_max_error"] = str(max(abs(Decimal(t)-Decimal(u))
                       for t,u in zip(b,raw["published"],strict=True)))
    return row


def compute(gp):
    version = subprocess.run([gp,"--version"],capture_output=True,text=True,check=True)
    version = (version.stdout+version.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version, "Use PARI/GP 2.17.3")
    raw = REFERENCE.read_bytes()
    inputs = json.loads(raw)
    benchmarks = [reference_row(gp,s) for s in inputs["benchmark"]]
    require(len(benchmarks) == 4 and all(b["valid"]
            and Decimal(b["published_max_error"]) <= AGREEMENT for b in benchmarks),
            f"Published benchmark failed: {benchmarks}")
    out = []
    for i,row in enumerate(inputs["forms"],start=1):
        ref = reference_row(gp,row)
        out.append(ref)
        print(f"Mellin state {i}/{len(inputs['forms'])}: {ref['index']} usable={ref['valid']}",flush=True)
    require(REFERENCE.read_bytes() == raw, "Reference fixture changed during run")
    hashes = {name:hash_bytes((HERE/name).read_bytes()) for name in CODE_NAMES+("reference.py",)}
    return dict(method="continuous_mellin",version=version,fixture_sha256=hash_bytes(raw),
                sources=hashes,benchmark=benchmarks,forms=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gp",default=os.environ.get("PARI_GP","gp"))
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = compute(args.gp)
    record(REPORT,result,args.write)
