"""Challenge the extra Kaiser-six reader at norm 53 with a full perturbation cube.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh six255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from pathlib import Path
import json

import observer255 as obs
from grade255 import certify, prices, Instrument, score, lookup
from window255 import full, MENU, P, GRIDS
from peel227 import mode, need, digest, encoded, lock, save


def audit():
    reader = full(MENU["quarter"])
    tests = json.loads(lock("window255.json"))["tests"]["selected_six"]
    need(digest(encoded(reader))==tests["reader"],"Wrong decoder")
    orig = obs.rows
    def select(p,m):
        need((p,m)==(P,"selected"),"Method")
        return reader
    tapes = [list(map(int,line.split())) for line in lock(GRIDS["selected"]).splitlines()]
    refs = json.loads(lock("grades255.json"))["rows"][:76]
    records = []
    try:
        obs.rows = select
        for i,(x,item) in enumerate(zip(tapes,refs,strict=True)):
            ref = item["ref"]
            r = Instrument(x,P,"selected")
            clean = score(obs.point(x,P,"selected"),ref)
            need(clean==tests["records"][i][0] and i==item["id"],"Clean point")
            cost = certify(x,ref,r)
            records.append(dict(id=i,cost=cost,pilot=prices(r),clean=clean))
    finally:
        obs.rows = orig
    return records


if __name__=="__main__":
    write = mode()
    table = audit()
    pins = {f:digest(lock(f)) for f in ("window255.py","window255.json","grade255.py","grades255.json",
            "cube254.py","observer255.py",GRIDS["selected"])}
    pins["six255.py"] = digest(Path(__file__).read_bytes())
    print(Counter((r["cost"]["lower"],r["cost"]["upper"]) for r in table))
    print("Raw",Counter(tuple(r["pilot"]["raw"]) for r in table))
    print("Nonzero",[(r["id"],r["pilot"]["raw"]) for r in table if lookup(r["cost"],0)!="pass"])
    save("six255.json",encoded(dict(inputs=pins,rows=table)),write)
