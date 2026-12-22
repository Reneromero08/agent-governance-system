"""Apply the unchanged reader to every blind candidate and target.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import json
from pathlib import Path
from read298 import PARITIES,FITS,NORMS,fresh,read,check


def run():
    data=json.loads(Path("waves299.json").read_bytes())
    check(data["ok"],"masked fit")
    designs=[{p:fresh(m,q,p) for p in PARITIES} for m,q in FITS]
    rows=[]
    for row in data["rows"]:
        fits=[read(f,a,d) for f,a,d in zip(row["fits"],data["addresses"],designs,strict=True)]
        rows.append(dict(seed=row["seed"],fits=fits))
    return dict(norms=NORMS,rows=rows)
