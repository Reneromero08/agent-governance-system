"""Generate numerical analytic-zero references in an isolated PARI process.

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

REPORT = HERE / "references.json"
SEARCHES = (((96,88,104),16),((144,152,112),32))
AGREEMENT = Decimal("1e-6")


def real_literal(value):
    number = Decimal(value)
    require(number.is_finite(), "Nonfinite PARI input")
    return str(number)


def pari_input(row, bits, divisor):
    r = real_literal(row["r"])
    require(len(row["coefficients"]) == 256, "Wrong reference coefficient budget")
    a = ",".join(real_literal(x) for x in row["coefficients"])
    # Parse numeric literals after setting the requested working precision.
    return (f"default(realbitprecision,{bits}); default(nbthreads,1);\n"
            f"L=lfuncreate([[{a}],0,[1+I*({r}),1-I*({r})],1,1,-1]);\n"
            'print("check=",lfuncheckfeq(L));\n'
            "V=lfuninit(L,[38]);\n"
            f'print("zeros=",lfunzeros(V,[.001,36],{divisor}));\n')


def solve(gp, row, bits, divisor):
    p = subprocess.run([gp,"-fq","-s","64000000"],input=pari_input(row,bits,divisor),
                       text=True,capture_output=True,timeout=80)
    require(p.returncode == 0 and not p.stderr.strip(), p.stderr.strip())
    records = dict(line.split("=",1) for line in p.stdout.splitlines())
    require(set(records) == {"check","zeros"}, "Unexpected PARI output")
    zeros = json.loads(records["zeros"],parse_float=Decimal,parse_int=Decimal)
    require(all(t.is_finite() and Decimal(".001") <= t <= 36 for t in zeros)
            and all(a < b for a,b in zip(zeros,zeros[1:])), "Invalid root order or interval")
    return dict(bits=bits,divisor=divisor,zeros=[str(z) for z in zeros],
                functional_equation=int(records["check"]))


def search(gp, row, precisions, divisor, failures):
    for bits in precisions:
        try:
            return solve(gp,row,bits,divisor)
        except (ValueError, KeyError, subprocess.TimeoutExpired) as exc:
            failures.append(dict(bits=bits,divisor=divisor,error=str(exc)))
    return None


def reference_row(gp, raw):
    failures = []
    baseline, fine = [search(gp,raw,precisions,d,failures) for precisions,d in SEARCHES]
    row = dict(index=raw["index"],row_sha256=raw["row_sha256"],
               searches=[baseline,fine],failures=failures,valid=False,max_mesh_shift=None)
    if baseline is None or fine is None:
        return row
    delta = None
    a,b = baseline["zeros"][:4],fine["zeros"][:4]
    if len(a) == len(b) == 4:
        delta = max(abs(Decimal(t)-Decimal(u)) for t,u in zip(a,b,strict=True))
    row.update(max_mesh_shift=None if delta is None else str(delta),
               valid=delta is not None and delta <= AGREEMENT)
    if "published" in raw:
        row["published"] = raw["published"]
        if row["valid"]:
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
        print(f"PARI state {i}/{len(inputs['forms'])}: {ref['index']} usable={ref['valid']}",flush=True)
    require(REFERENCE.read_bytes() == raw, "Reference fixture changed during run")
    return dict(version=version,fixture_sha256=hash_bytes(raw),
                code_sha256=hash_bytes(Path(__file__).read_bytes()),
                benchmark=benchmarks,forms=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gp",default=os.environ.get("PARI_GP","gp"))
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = compute(args.gp)
    record(REPORT,result,args.write)
