"""Read the reserved logical outputs only after the detector family and challenges are sealed.

FRAME: readout
OFF-FRAME: separate scalar verification and control evaluations only
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from families import Family,check,indices,unpack
from instrument import build,permutation

ROOT = Path(__file__).resolve().parent


def actions(dem):
    # Read whole instructions, including all constituents of a composite
    # mechanism. Repeated targets in the same instruction cancel.
    columns = []
    for instruction in dem.flattened():
        if instruction.type!="error":
            continue
        sensors = logical = 0
        for t in instruction.targets_copy():
            if t.is_relative_detector_id():
                sensors ^= 1<<t.val
            elif t.is_logical_observable_id():
                logical ^= 1<<t.val
            else:
                check(t.is_separator(),"Unexpected target")
        columns.append((sensors,logical))
    check(len(columns)==dem.num_errors and dem.num_observables==1,"Changed circuit")
    return columns


def independent_rank(columns,d):
    # Eliminate physical rows in detector order. The learner
    # eliminates anonymized columns in record order.
    rows = [bytearray((len(columns)+7)//8) for _ in range(d+1)]
    for i,(s,b) in enumerate(columns):
        for t in indices(s|(b<<d)):
            rows[t][i//8] |= 1<<(i%8)
    pivots = {}
    for i,row in enumerate(rows):
        if i==d:
            rank = len(pivots)
        z = int.from_bytes(row,"little")
        while z:
            k = z & -z
            if k not in pivots:
                pivots[k] = z
                break
            z ^= pivots[k]
    return rank,len(pivots)


def replay(dem,ids,patterns):
    # Separate dense, unpacked implementation of the interventions.
    sampler = dem.compile_sampler(seed=961353)
    bits = np.zeros((len(patterns),len(ids)),dtype=np.bool_)
    for i,row in enumerate(patterns):
        check(len(set(row))==len(row),"Repeated stimulus")
        for j in row:
            bits[i,ids[j]] = True
    det,obs,_ = sampler.sample(len(patterns),recorded_errors_to_replay=bits)
    return det,obs[:,0]


def audit(row,period):
    key = row["key"]
    dem = build(key)
    ids,coords = permutation(key,dem.num_errors,dem.num_detectors)
    columns = actions(dem)
    rank,joint = independent_rank(columns,dem.num_detectors)
    inverse = {p:i for i,p in enumerate(coords)}
    observed = [sum(1<<inverse[k] for k in indices(columns[j][0])) for j in ids]
    check(observed==unpack(row["columns"],row["width"]) and
          row["width"]==dem.num_detectors and row["probes"]==len(ids),"Observation changed")
    family = Family(observed,period)
    check(family.receipt()==row["family"] and len(family.pivots)==rank and
          len(family.free)==len(ids)-rank,"Rank mismatch")
    used = {i for i,c in family.free}
    check(len(used)==len(family.free) and used.isdisjoint(family.pivots),
          "Non-independent generators")
    odd = 0
    witness = None
    for i in range(len(family.free)):
        support = family.generator(i)
        check(support[0]==family.free[i][0] and not used.intersection(support[1:]),
              "Free coordinate mismatch")
        value = effect = 0
        for j in support:
            signature,logical = columns[ids[j]]
            value ^= signature
            effect ^= logical
        check(value==0,"False equality")
        if effect:
            odd += 1
            if witness is None:
                witness = support
    check(joint-rank==int(witness is not None),"Logical rank mismatch")
    tests = row["tests"]
    patterns = [s for trial in tests for s in (trial["left"],trial["right"])]
    if witness is not None:
        patterns.extend([[],witness])
    det,obs = replay(dem,ids,patterns)
    if witness is not None:
        check(np.array_equal(det[-2],det[-1]) and obs[-2]!=obs[-1],"Witness did not replay")
    totals = Counter()
    for i,trial in enumerate(tests):
        same = np.array_equal(det[2*i],det[2*i+1])
        exact = []
        for name in ("left","right"):
            target = 0
            for a in trial[name]:
                target ^= columns[ids[a]][0]
            exact.append(target)
        check(same==(exact[0]==exact[1]),"Instruction and replay mismatch")
        totals.update(pairs=1,same=int(same),learned=int(same==trial["same"]),
                      integer=int(same==trial["old"]),count=int(same==trial["count"]),
                      logical_disagreement=int(same and obs[2*i]!=obs[2*i+1]),
                      exact=1)
        totals[trial["kind"]] += 1
        totals[trial["kind"]+"_right"] += int(trial["same"]==same)
    return dict(key=key,dimension=len(ids),detectors=dem.num_detectors,
                rank=rank,joint_rank=joint,nullity=len(family.free),
                odd_generators=odd,witness=witness,tests=dict(totals))


def main(mode,pin):
    check(mode in ("check","record"),"Bad mode")
    raw = (ROOT/"detectors.holo").read_bytes()
    check(sha256(raw).hexdigest()==pin,"Wrong detector commitment")
    data = json.loads(raw)["geometry"]["coordinates"]
    check([tuple(r["key"]) for r in data["rows"]]==[
        (d,b,m) for d in (5,7,9,11) for b in ("x","z") for m in ("depol","meas")],
        "Wrong challenge set")
    totals = Counter()
    receipts = []
    for row in data["rows"]:
        result = audit(row,data["period"])
        receipts.append(result)
        totals.update(result["tests"])
        totals.update(records=result["dimension"],rank=result["rank"],generators=result["nullity"],
                      ambiguous=int(result["witness"] is not None))
        print(result["key"],result["rank"],result["joint_rank"],result["tests"]["learned"],flush=True)
    body = dict(pin=pin,cases=receipts,totals=dict(totals))
    content = (json.dumps(body,sort_keys=True,indent=2)+"\n").encode()
    path = ROOT/"stim.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as f:
            f.write(content)
    check(path.read_bytes()==content,"Changed audit")
    print(totals,sha256(content).hexdigest(),flush=True)


if __name__=="__main__":
    main(*sys.argv[1:])
