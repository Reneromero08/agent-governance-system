"""Verify only the leaf data and union proof without importing any Study 265 search.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bare265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import base64
import zlib
import json
import numpy as np
from double261 import N
from grade254 import load
from wall264 import Frame,bank,guards,certify,GRID,SAFE
from peel227 import mode,save,encoded,need,digest,lock

# No prior membership masks or successful grades enter the proof.
SRC = tuple("""
bare265.py CompassMask.lean MEET265.md BASIS264.md double261.py double261.json
attacks264.json tree264.json reuse264.json compact265.json pack265.json
live265.json meet265.json wall264.py attacks264.py grade261.py worlds261.py
sites262.py offer262.py jet263.json challenge263.json prices264.py
pick263.py coherent262.py grade254.py peel227.py
""".split())


def vectors(trial):
    legacy = load("attacks264.json")["pack"]["proposals"]
    table = load("tree264.json")["trace"]
    rows = legacy+[table[r["node"]]["witness"] for r in load("reuse264.json")["records"]]
    pool = load("pack265.json")
    compact = load("compact265.json")["trials"]
    v = []
    for name,k in pool["arms"]["active"]["refs"]:
        need(name in ("base","active","compact"),"Origin")
        src = rows[k] if name=="base" else (
            compact[k] if name=="compact" else pool["trials"][k])["q"]
        v.append(src["point"])
    for t in load("live265.json")["trials"]+[trial]:
        v.extend(b["q"]["point"] for b in t["work"] if "q" in b)
    return v


def derive(nodes,sets):
    # Complement representation. At an internal node each site
    # in the pivot has to be absent from some child's support.
    universe = (1<<N)-1
    outside,depths = [],[]
    for idx,(r,*kids) in enumerate(nodes):
        pivot = sets[r]
        need(pivot>0 and all(0<=i<idx for i in kids),"Bad reference")
        absent = universe^pivot
        covered = 0
        for i in kids:
            covered |= outside[i]
            absent &= outside[i]
        need(not kids or (pivot&covered)==pivot,"Open branch")
        outside.append(absent)
        depths.append(1+min((depths[i] for i in kids),default=0))
    return depths[-1],N-outside[-1].bit_count()


def run():
    t = load("meet265.json")["trials"][0]
    nodes = json.loads(zlib.decompress(base64.b64decode(t["dag"]["payload"],validate=True)))
    v = vectors(t)
    need(len(v)==644 and len(nodes)==t["root"]+1,"Indexing")
    used = sorted({row[0] for row in nodes})
    f = Frame()
    debit = guards()
    A = bank(f)
    A.flags.writeable = False
    before = digest(A.tobytes())
    sets,evidence = {},[]
    for r in used:
        need(0<=r<len(v),"Mask")
        pt = v[r]
        need(len(pt)==140 and all(type(k)==int for k in pt)
             and all(abs(k)<=GRID for k in pt[:-1]) and abs(pt[-1])<=143*GRID,"Point")
        y = np.asarray(pt[:-1],dtype=np.int64)@A.T+pt[-1]*GRID
        ix = np.where((y>SAFE)|(y< -SAFE))[0].tolist()
        b = certify(f,A,dict(point=pt,exception=ix),True)
        need(b["exception"]==ix and b["direct"]["pass_direct"] and b["passed"],"Pair")
        sets[r] = sum(1<<j for j in ix)
        evidence.append(dict(r=r,size=len(ix),digest=digest(encoded(ix)),
                             series=b["lower"],independent=b["direct"]["lower"]))
    depth,scope = derive(nodes,sets)
    need(before==digest(A.tobytes()),"Table changed")
    summary = dict(depth=depth,nodes=len(nodes),pairs=len(sets),sites=scope,
                   minimum=min(r["independent"] for r in evidence),
                   series=min(r["series"] for r in evidence),cost=63*depth)
    print("Standalone",summary,flush=True)
    return dict(summary=summary,proofs=evidence,rows=before,charge=debit)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in SRC}
    save("bare265.json",encoded(dict(inputs=pins,**run())),write)
