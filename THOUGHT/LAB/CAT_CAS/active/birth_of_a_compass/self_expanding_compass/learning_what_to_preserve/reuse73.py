"""Analyst follow-up. One failed pair cuts whole sets of plans.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
from time import perf_counter
import json
import sys

from audit73 import HERE,PARENT,records,absolute,compare
from worlds73 import draw,SEED
from matrix73 import Universe,deficits,bits
from menu73 import options,preview,RACK
from grade72 import physical


def hit(column,need):
    # Column j marks all plans containing adapter j. The same bit
    # must survive at least 'need' different detecting contacts.
    once = twice = 0
    for v in column:
        twice |= once&v
        once |= v
    return once if need==1 else twice


def search(U,perms,arm):
    # Fixed order, unchanged table first. Neither oracle scores nor
    # the two original proposals enter the ordering.
    wires = U.arrays+([RACK] if U.world["fallback"] else [])
    wires = sorted(wires,key=lambda w:(len(set(w)-set(U.first)),w))
    assert wires[0]==U.first
    members = [sum(1<<i for i,w in enumerate(wires) if j in w) for j in range(len(U.bank))]
    prefix = []
    boot = next(bits(U.failed))
    attempts = probes = work = 0
    for index,pi in enumerate(perms):
        alive = (1<<len(wires))-1
        if index==0:
            alive ^= 1
        def cut(pos):
            nonlocal probes,work
            detectors = preview(U,pi,[U.absolute(pos)])
            need = 1+((U.double>>pos)&1)
            probes += 1
            work += len(detectors)
            return hit((v for v,b in zip(members,detectors,strict=True) if b),need)
        if arm!="plain":
            if not index:
                alive &= cut(boot)
                prefix.append(boot)
            elif arm=="carry":
                for prev in prefix:
                    alive &= cut(prev)
                    if not alive:
                        break
        slots = U.columns(pi,range(len(U.bank))) if alive else None
        while alive:
            lowest = alive&-alive
            j = lowest.bit_length()-1
            bad = deficits((slots[k] for k in wires[j]),U.single,U.double)
            attempts += 1
            if not bad:
                return attempts,probes,work,[index,list(wires[j])]
            if arm=="plain":
                alive ^= lowest
                continue
            pos = next(bits(bad))
            prefix.append(pos)
            alive &= cut(pos)
            assert not alive&lowest
    return attempts,probes,work,None


def study(mode):
    learning,choices,scores = records()
    rule = learning["fit"]["index"]
    rows = []
    stats = {a:Counter() for a in ("plain","local","carry")}
    times = Counter()
    for x,y in zip(choices["rows"],scores["rows"],strict=True):
        if not x["lost"]:
            continue
        world = draw(*x["key"],SEED,PARENT)
        U = Universe(world)
        moves,_ = options(U,"learned",rule)
        perms = [U.id]+[m for m in moves if m is not None]
        assert all(U.compatible(pi) for pi in perms)
        detail = {}
        for arm in stats:
            U.cache = {}
            t = perf_counter()
            detail[arm] = search(U,perms,arm)
            times[arm] += perf_counter()-t
            attempts,probes,work,out = detail[arm]
            assert out==detail["plain"][3]
            stats[arm].update(attempts=attempts,projections=probes,contacts=work,
                              won=int(bool(out)),different=int(bool(out) and out[0]!=0),
                              closed=int(out is None),complete_in_two=int(attempts<=2))
            for k in (1,2,4,8,16,32,64):
                stats[arm][k] += int(bool(out) and attempts<=k)
        assert (bool(out) and out[0]==0)==(y["best_frozen"]==0)
        if out:
            i,w = out
            pi = perms[i]
            assert not compare(list(absolute(world,pi,w)))
            u,g,z = world["device"]
            f = [(z[j]-u[k])%U.q for k,j in enumerate(pi)]
            plan = dict(ok=1,actions=[U.bank[j] for j in w])
            proof = physical(world["task"],(u,g),f,plan)
            detail["events"] = proof["events"]
            detail["repair"] = [int(i!=0),int(tuple(w)!=U.first)]
        rows.append(dict(key=x["key"],**detail))
    data = dict(source=sha256((HERE/"scores73.holo").read_bytes()).hexdigest(),rows=rows)
    content = "".join(json.dumps(v,separators=(",",":"),sort_keys=True)+"\n"
                      for v in [dict(parent=data["source"]),*rows]).encode()
    name = HERE/"counterexamples73.jsonl"
    if mode=="record" and not name.exists():
        with name.open("xb") as fp:
            fp.write(content)
    assert name.read_bytes()==content
    for a,v in stats.items():
        print(a,dict(v),"seconds",round(times[a],3))
    print("identical decisions",len(rows),"verified histories",sum(r.get("events",0) for r in rows))
    print("edits",Counter(tuple(r["repair"]) for r in rows if r.get("repair")))
    print("receipt",sha256(content).hexdigest())


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    study(sys.argv[1])
