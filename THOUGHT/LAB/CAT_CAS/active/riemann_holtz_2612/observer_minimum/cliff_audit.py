"""Independent fixture reduction, return audit, tiny exact search and Lean cuts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B cliff_audit.py
OFF_MOONSHOT: a two-stage observer, no unbounded workspace inference
"""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]))
from FORMALGEN.formalgen.obligations import assess

M = 2**64
B = M//2


def tiny(kind):
    # Two 2-bit words, one clean label bit, 4 possible answers. Enumerate
    # all encoders, including ones depending on more than the answer.
    # For each label the decoder can stop now, probe either word first,
    # then stop on every monochrome fiber, or probe the remaining word.
    grid = list(product(range(4),repeat=2))
    target = [x^y if kind=="xor" else (2,0,3,1)[(x+y)%4] for x,y in grid]
    bands = [[sum(1<<i for i,pair in enumerate(grid) if pair[k]==t)
              for t in range(4)] for k in (0,1)]
    colors = [sum(1<<i for i,v in enumerate(target) if v==t) for t in range(4)]
    def optimum(mask):
        if any(mask & color == mask for color in colors):
            return 0,0
        costs = []
        for axis in bands:
            # Each row and column is a permutation of the four answers.
            both = sum(h for line in axis if (h:=(line & mask).bit_count())>1)
            costs.append((mask.bit_count()+both,1+int(bool(both))))
        return min(costs)
    totals = []
    worst = []
    for label in range(65536):
        a,b = optimum(label)
        c,d = optimum(65535-label)
        totals.append(a+c)
        worst.append(max(b,d))
    assert min(totals)==totals[colors[0]]==24 and min(worst)==2
    return dict(encoders=len(totals),cases=16,minimum_total=min(totals),
                achievers=totals.count(24),minimum_worst=min(worst))


def formal():
    # Four possible fields, two orientations and both initial bits.
    # Each future includes all four possible late questions.
    cuts = {}
    for timing in ("settled","due","retarget"):
        rows = []
        for f,g in product(range(4),(0,1)):
            debt = {"settled":0,"due":g,"retarget":f%2}[timing]
            rows.append(dict(future=[f^q for q in range(4)],permutation=[debt,1-debt]))
        cert = assess(rows)
        assert cert["proof"]["kernel"]=="lean_kernel_verified"
        assert cert["plan"]["bits"]==2+int(timing=="due")
        assert cert["plan"]["predictive_safe"]==(timing!="due")
        cuts[timing] = dict(histories=rows,decision=cert)
    return cuts


def reread(group,j,expected):
    kind,n,seed = group.split("-")
    r = Random(int(seed)+j)
    words = [r.getrandbits(64) for _ in range(int(n)-1)]
    field = (j%4)*2**61 + r.getrandbits(61)
    goal = M-1-field if j>=4 else field
    def advance(x,w):
        if kind=="xor":
            return x^w
        high,low = divmod((x+w)%M,2**47)
        return low*2**17+high
    state = 0
    for w in words:
        state = advance(state,w)
    last = state^goal if kind=="xor" else ((goal%2**17)*2**47 + goal//2**17-state)%M
    state = advance(state,last)
    raw = b"".join(w.to_bytes(8,"little") for w in words+[last])
    assert sha256(raw).hexdigest()==expected["sha256"]
    q = r.getrandbits(63)
    f,g,h = min(state,M-1-state),state//B,words[0]//B
    assert (f,g,h,q)==tuple(expected[k] for k in ("F","g","first","q"))
    return f,g,h,q


def audit():
    raw = json.loads((HERE/"cliff_runs.json").read_bytes())
    summary = json.loads((HERE/"cliff_summary.json").read_bytes())
    pairs = json.loads((HERE/"cliff_pairs.json").read_bytes())
    datasets = {(name,j):reread(name,j,row) for name,rows in raw["fixtures"].items()
                for j,row in enumerate(rows)}
    assert len(datasets)==32
    counts,wall,returned,issued = {},{},{},{}
    for key,(wire,answer,p,r) in raw["counts"].items():
        name,j,d,c,a,s = key.split("/")
        j,d,c = int(j),int(d),int(c)
        f,g,h,q = datasets[name,j]
        first,final = bytes.fromhex(wire),bytes.fromhex(answer)
        z = first[8]
        code = int.from_bytes(first[:8],"little")
        assert len(first)==len(final)==10 and code<2**c and z<=1
        assert first[9]==bin(f).count("1") and final[8]==d
        assert int.from_bytes(final[:8],"little")==f^q
        debt = g if a in ("parity","snapshot","orientation") else (
               h if a=="cheap" else f%2 if a=="retarget" else 0)
        assert z^debt==d
        if a=="replay":
            assert code==0 and r[1]>0
        elif r[1]==0:
            assert code % B==f
            if a in ("snapshot","parity"):
                assert code//B==(d if a=="snapshot" else g)
        elif a in ("orientation","cheap"):
            assert code==f
        else:
            assert code==2**c-1
        k = name,str(c),a,s
        counts[k] = counts.get(k,0)+p[0]+r[0]
        wall[k] = [x+y for x,y in zip(wall.get(k,[0]*3),raw["timing"][key])]
        issued[key],returned[key] = d,final[8]
    assert len(issued)==2560 and issued==returned
    digest = sha256(bytes(issued[k] for k in sorted(issued))).hexdigest()
    assert digest==sha256(bytes(returned[k] for k in sorted(returned))).hexdigest()
    for name,group in summary["strata"].items():
        for cap,arms in group["capacities"].items():
            for arm,v in arms.items():
                ks = [(name,cap,arm,s) for s in ("normal","unroll")]
                assert v["ledger"]["instructions"]==min(counts[k] for k in ks)
                assert v["best_wall_ns"]==min((wall[k] for k in ks),key=median)
        table = group["capacities"]["63"]
        ratio = table["early"]["ledger"]["instructions"]/table["direct"]["ledger"]["instructions"]
        assert pairs["rows"][name]["candidate"]["value"]==ratio==group["early_over_direct"]
    return dict(pairs=len(issued),loan_sha256=digest,
                tiny={kind:tiny(kind) for kind in ("xor","sum_permuted")},cuts=formal())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("checks required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--record",action="store_true")
    start = perf_counter()
    record = parser.parse_args().record
    result = audit()
    receipt = HERE/"cliff_audit.json"
    if record:
        with receipt.open("x",encoding="ascii") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    assert result==json.loads(receipt.read_bytes())
    print("Checked",result["pairs"],"jobs, three live Lean cuts and",result["tiny"],
          "elapsed seconds",perf_counter()-start)
