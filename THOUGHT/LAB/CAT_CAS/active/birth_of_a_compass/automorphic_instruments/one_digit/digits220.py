"""Revisit all catalogue rounding disagreements with the two high-precision modular solves.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh digits220.py --gp "$PARI_GP" --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import subprocess

from band220 import check, committed, finish, options, pins, require, translated
from digitbase import micro
import reach218
from resolve67 import RULES, compute
from score198 import align
from shift212 import P

SRC = ("digits220.py","resolve67.py","score198.py","shift212.py","results.json",
       "catalogue.json","eleven.json",*reach218.SRC)


def main(args):
    committed("results","catalogue","eleven")
    src = pins(*SRC)
    gp = args.gp
    v = subprocess.run([gp,"--version"],capture_output=True,text=True,check=True)
    version = (v.stdout+v.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version,"PARI version")
    sha = sha256(Path(gp).read_bytes()).hexdigest()
    packets = check("eleven.json")["packets"]
    ordered = align(check("catalogue.json")["forms"],packets,11)
    warnings = check("results.json")["health"]["different_cells"]
    with translated(reach218):
        bank = reach218.read()
    ids = [(i,p) for i,f in enumerate(ordered) for p in P[:11]
           if micro(f["first"][p-1])!=micro(f["second"][p-1])]
    require(sorted([ordered[i]["index"],p] for i,p in ids)==sorted(warnings),"Different cell set")
    rows = []
    for i,p in ids if args.write else reversed(ids):
        f = ordered[i]
        col = P.index(p)
        m = packets[i][col]
        refs = []
        for j in (0,1) if args.write else (1,0):
            r = compute(gp,(f,j))
            print("Solved",i,p,j,flush=True)
            refs.append(r)
        refs.sort(key=lambda u:u["rule"])
        predictions = [Q(r["modes"][p-1].replace(" ","")) for r in refs]
        delta = abs(predictions[0]-predictions[1])
        movement = abs(Q(refs[0]["r"])-Q(refs[1]["r"]))
        valid = (delta<=Q("1e-13") and movement<=Q("1e-15") and
                 all(t["residual"]<1e-25 and t["through47"]<=1e-5 and t["change_r"]<=1e-8 and
                     t["hecke"]<=1e-11 for t in refs))
        values = [Q(f[k][p-1]) for k in ("first","second")]+predictions
        sparse = bank[i][0]
        if not sparse["abstained"]:
            values.append(Q(sparse["fit"]["weights"][col]))
        row = dict(packet=i,index=f["index"],prime=p,m=m,grids=refs,valid=valid,gap=str(delta),
                   shift=str(movement),offsets=[float(v*10**6-m) for v in values],
                   cells=[micro(v) for v in values])
        print(i,p,valid,row["offsets"],float(delta),float(movement),[t["hecke"] for t in refs],flush=True)
        rows.append(row)
    if not args.write:
        rows.reverse()
    finish("digits.json",src,args.write,version=version,binary=sha,rules=RULES,rows=rows,
           scope="Grid one, grid two, 160-bit and 192-bit solves, then original fit where present. "
                 "The solves use the second catalogue as a starting guess. No change to any forecast "
                 "or credit. Agreement is numerical and does not certify the underlying exact coefficient.")


if __name__=="__main__":
    main(options(__doc__))
