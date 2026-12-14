"""Resolve all catalogue and transmitted cell disagreements, including the untransmitted prime 37.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh digits224.py --gp "$PARI_GP" --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as Q
from functools import partial
from hashlib import sha256
from pathlib import Path
import subprocess

from band224 import prior, require, scope, options
from digitbase import micro
from band194 import P as CELL_PRIMES
from resolve67 import RULES, compute
from score198 import align
from shift212 import P
import profile_compare220 as profile

DATA = ("results","catalogue","eleven","primary",*profile.PARTS)
SRC = ("digits224.py","digits220.py","band194.py","resolve67.py","score198.py","shift212.py",
       "score194.py","profile_compare220.py",*profile.SRC,*(k+".json" for k in DATA))


def run(args):
    prior.committed(*DATA)
    require(1<=args.workers<=4,"Worker count")
    src = prior.pins(*SRC)
    gp = args.gp
    v = subprocess.run([gp,"--version"],capture_output=True,text=True,check=True)
    version = (v.stdout+v.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version,"PARI version")
    sha = sha256(Path(gp).read_bytes()).hexdigest()
    d = {k:prior.check(k+".json") for k in DATA}
    packets = d["eleven"]["packets"]
    forms = align(d["catalogue"]["forms"],packets,11)
    _,fitted = profile.merged(d)
    warnings = d["results"]["health"]["different_cells"]
    inputs = set(P[:11])
    require(inputs==set(d["eleven"]["primes"]) and set(CELL_PRIMES)>=inputs,"Which cells were supplied")
    catalog = {(i,p) for i,f in enumerate(forms) for p in CELL_PRIMES
               if micro(f["first"][p-1])!=micro(f["second"][p-1])}
    require(sorted([forms[i]["index"],p] for i,p in catalog)==sorted(warnings),"Different cell set")
    disputed = {(r["packet"],p) for r in d["primary"]["rows"] if not r["abstained"]
                for p in r["weight"]["cells"]}
    require(disputed=={(i,p) for i,v in enumerate(fitted) if not v["abstained"] for p in inputs
                        if micro(v["fit"]["weights"][P.index(p)])!=packets[i][P.index(p)]},"Lost fit cell")
    keys = sorted(catalog|disputed)
    ids = sorted({i for i,p in keys})
    tasks = [(i,j) for i in ids for j in (0,1)]
    if not args.write:
        tasks.reverse()
    refs = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        work = pool.map(partial(compute,gp),[(forms[i],j) for i,j in tasks])
        for (i,j),result in zip(tasks,work,strict=True):
            require(result["index"]==forms[i]["index"] and result["rule"]==j,"Solve alignment")
            refs[i,j] = result
            print("Solved",i,j,flush=True)
    rows = []
    for i,p in keys:
        f = forms[i]
        s = fitted[i]
        a,b = pair = [refs[i,j] for j in (0,1)]
        values = [Q(f[k][p-1]) for k in ("first","second")]
        u,w = [Q(j["modes"][p-1].replace(" ","")) for j in pair]
        gap = abs(u-w)
        motion = abs(Q(a["r"])-Q(b["r"]))
        valid = gap<=Q("1e-13") and motion<=Q("1e-15") and all(
            t["residual"]<1e-25 and t["through47"]<=1e-5 and t["change_r"]<=1e-8 and
            t["hecke"]<=1e-11 for t in pair)
        values.extend([u,w])
        if not s["abstained"]:
            values.append(Q(s["fit"]["weights"][P.index(p)]))
        m = micro(values[0])
        if p in inputs:
            require(m==packets[i][P.index(p)],"Transmitted cell")
        row = dict(packet=i,index=f["index"],prime=p,transmitted=p in inputs,catalogue=(i,p) in catalog,
                   fit_fault=(i,p) in disputed,origin=m,gap=str(gap),shift=str(motion),valid=valid,
                   offsets=[float(x*10**6-m) for x in values],cells=[micro(x) for x in values])
        print(i,p,valid,row["transmitted"],row["cells"],flush=True)
        rows.append(row)
    prior.finish("digits.json",src,args.write,version=version,binary=sha,rules=RULES,rows=rows,
                 solves=[dict(packet=i,grids=[refs[i,j] for j in (0,1)]) for i in ids],
                 scope="Union of the entire catalogue warning set and the primary input faults. "
                       "First grid, second grid, two numerical solves, fitted value. Only primes "
                       "through 31 were sent. The origin for offsets is always grid one. No regrading.")


if __name__=="__main__":
    with scope():
        run(options(__doc__))
