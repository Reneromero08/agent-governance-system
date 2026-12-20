"""Future occupancy, measured once under observer-minimum/002.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B occupancy.py --verify
"""
from bisect import bisect_left
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
import sys
from time import process_time_ns
import tracemalloc

import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
GATE = LAB / "_research/gates/observer-minimum"
PLAN = GATE / "002.plan.json"
RESULT = GATE / "002.result.json"
RAW = HERE / "occupancy_runs.jsonl"
PAIRS = HERE / "occupancy_pairs.json"
M = 1 << 32
SEEDS = range(68101, 68108)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def endpoints(hands, shift, modulus=M):
    width = 1 << shift
    left = list(range(-1, modulus-1, width))
    first = list(range(width-1, modulus, width))
    for x in hands:
        i = x >> shift
        if x > left[i]:
            left[i] = x
        if x < first[i]:
            first[i] = x
    right = [v-width for v in first[1:]]
    right.append(first[0]+modulus-width)
    return left, right


def build(name, hands, shift, modulus=M):
    if name == "search":
        xs = sorted(hands)
        xs.append(xs[0]+modulus)
        return xs
    low, high = endpoints(hands, shift, modulus)
    if name == "arrays":
        return low, high
    if name == "pairs":
        return list(zip(low, high))
    return [(l,h) if l<h else None for l,h in zip(low,high)]


def search(xs, starts, shift):
    width = 1 << shift
    return bytes(xs[bisect_left(xs,x)] < x+width for x in starts)


def arrays(index, starts, shift):
    low, high = index
    return bytes(x<=low[x>>shift] or x>high[x>>shift] for x in starts)


def pairs(index, starts, shift):
    return bytes(x<=bounds[0] or x>bounds[1] for x in starts
                 for bounds in (index[x>>shift],))


def gaps(index, starts, shift):
    return bytes(bounds is None or x<=bounds[0] or x>bounds[1] for x in starts
                 for bounds in (index[x>>shift],))


ARMS = dict(search=search, arrays=arrays, pairs=pairs, gaps=gaps)


def job(name, hands, starts, shift):
    return ARMS[name](build(name,hands,shift), starts, shift)


def small():
    total = 0
    for bits in (2,3,4):
        size = 1 << bits
        starts = tuple(range(size))
        for shift in range(bits):
            patterns = {}
            for mask in range(1,1 << size):
                hands = tuple(i for i in starts if mask >> i & 1)
                expected = bytes(any((v-x)%size < 1 << shift for v in hands) for x in starts)
                for name, fn in ARMS.items():
                    index = build(name,hands,shift,size)
                    assert fn(index,starts,shift) == expected
                assert patterns.setdefault(expected,index)==index
                total += 1
    print("exhaustive nonempty panels and widths",total,flush=True)


def panel(seed, row, i):
    b, mode = row.split("-")
    b = int(b)
    shift = 32-(b.bit_length()-1)
    rng = Random(f"window/{seed}/{row}/{i}")
    offset = rng.getrandbits(32)
    if mode=="cluster":
        hands = tuple(((rng.getrandbits(32) & ~(2 << shift))+offset)%M for _ in range(4*b))
    else:
        hands = tuple(rng.getrandbits(32) for _ in range(b*(2 if mode=="light" else 6)))
    starts = tuple(rng.getrandbits(32) for _ in range(64*b))
    return hands, starts, shift, rng.getrandbits(32)


def sweep(hands, starts, shift):
    # Each hand contributes [x-W+1,x] to the starts it covers.
    # Merge starts with signed range endpoints. Events precede tied queries.
    x = np.array(hands,dtype=np.int64)
    lo, end = x-(1<<shift)+1, x+1
    positions = np.concatenate((lo%M,end%M,np.asarray(starts,dtype=np.int64)))
    order = positions.argsort(kind="stable")
    changes = np.zeros(len(order),dtype=np.int32)
    n = len(hands)
    changes[:n], changes[n:2*n] = 1,-1
    depth = np.cumsum(changes[order])+np.count_nonzero(lo%M >= end%M)
    hits = np.empty(len(order),dtype=np.uint8)
    hits[order] = depth>0
    return hits[2*n:].tobytes()


def footprint(obj):
    seen = set()
    def size(x):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        return sys.getsizeof(x)+(sum(map(size,x)) if isinstance(x,(tuple,list)) else 0)
    return size(obj)


def memory(hands, starts, shift):
    sizes = {}
    for name in ARMS:
        tracemalloc.start()
        job(name,hands,starts,shift)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        sizes[name]=[footprint(build(name,hands,shift)),peak]
    return sizes


def run_panel(seed, row, i, j, measure):
    hands,starts,shift,turn = panel(seed,row,i)
    names = list(ARMS)
    if (seed+i)%2:
        names.reverse()
    k = (seed+j+i//2)%4
    order = names[k:]+names[:k]
    record = dict(seed=seed,row=row,i=i,order=order)
    if measure:
        times = {}
        outputs = {}
        for name in order:
            start = process_time_ns()
            answer = job(name,hands,starts,shift)
            times[name] = process_time_ns()-start
            outputs[name] = answer
        record["ns"] = times
    expected = sweep(hands,starts,shift)
    if measure:
        assert all(ans==expected for ans in outputs.values())
    else:
        assert job("gaps",hands,starts,shift)==expected
    rotated = job("gaps",tuple((x+turn)%M for x in hands),tuple((x+turn)%M for x in starts),shift)
    assert expected==rotated
    index = build("gaps",hands,shift)
    record.update(output=sha256(expected).hexdigest(),signal=expected.count(0),noise=0,
                  full=index.count(None),queries=len(expected))
    if measure and seed==SEEDS.start and i==0:
        record["bytes"] = memory(hands,starts,shift)
    return record


def execute():
    assert not RESULT.exists() and not PAIRS.exists()
    with RAW.open("x") as f:
        meta = dict(source=digest(Path(__file__)),plan=digest(PLAN),python=sys.version,
                    platform=platform.platform(),numpy=np.__version__)
        print(json.dumps(meta),file=f,flush=True)
        for seed in SEEDS:
            for j,row in enumerate(json.loads(PLAN.read_text())["holdouts"]):
                for i in range(max(1,16384//int(row.split("-")[0]))):
                    rec = run_panel(seed,row,i,j,True)
                    print(json.dumps(rec),file=f,flush=True)
            print("finished seed",seed,flush=True)


def score(replay):
    lines = iter(map(json.loads,RAW.read_text().splitlines()))
    meta = next(lines)
    assert meta["source"]==digest(Path(__file__)) and meta["plan"]==digest(PLAN)
    keys = json.loads(PLAN.read_text())["holdouts"]
    sums = {k:[] for k in keys}
    for seed in SEEDS:
        for j,row in enumerate(keys):
            ts = dict.fromkeys(ARMS,0)
            signal = 0
            for i in range(max(1,16384//int(row.split("-")[0]))):
                rec = next(lines)
                assert (rec["seed"],rec["row"],rec["i"])==(seed,row,i)
                assert rec["noise"]==0 and list(rec["ns"])==rec["order"]
                assert sorted(rec["order"])==sorted(ARMS)
                for name,t in rec["ns"].items():
                    assert type(t) is int and t>0
                    ts[name]+=t
                signal+=rec["signal"]
                if replay:
                    check = run_panel(seed,row,i,j,False)
                    assert check == {k:v for k,v in rec.items() if k not in ("ns","bytes")}
            sums[row].append((ts,signal))
    assert next(lines,None) is None
    costs=dict(dirty_bits=0,phase_bits=32)
    rows={}
    for key,blocks in sums.items():
        ratios=[t["gaps"]/min(t[a] for a in ARMS if a!="gaps") for t,_ in blocks]
        value=median(ratios)
        margin=max(abs(x-value) for x in ratios)
        rows[key]=dict(baseline=dict(value=1,costs=costs),candidate=dict(value=value,costs=costs),
                       uncertainty=margin,valid=True,signal=min(s for _,s in blocks),noise=0)
        print(key,round(value,3),round(margin,3),sum(x<1 for x in ratios),flush=True)
    return dict(plan_sha256=digest(PLAN),trials=["canonical-gaps"],rows=rows)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in (["--measure"],["--verify"],["--score"]):
        raise SystemExit("use python3 -B occupancy.py --verify")
    measuring = sys.argv[1]=="--measure"
    if sys.argv[1]!="--score":
        small()
    if measuring:
        execute()
    def record(path,data):
        text = json.dumps(data,indent=2)+"\n"
        if measuring:
            with path.open("x") as f:
                f.write(text)
        else:
            assert path.read_text()==text
    record(PAIRS,score(sys.argv[1]=="--verify"))
    record(RESULT,dict(evidence=str(PAIRS.relative_to(LAB)),sha256=digest(PAIRS),
                       replay="python3 -B "+str((HERE/"occupancy.py").relative_to(LAB))+" --verify",
                       limits="Host CPython occupancy only. Raw SHA256 "+digest(RAW)))
