"""Classify subsets of the original eleven rounding cells and bracket target uncertainty.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pivot216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band216 import check, committed, finish, options, pins, require
from cells216 import audit, measure, micro
import cells216
from face216 import hull, source
from order212 import engine
from theory194 import proof

SRC = ("pivot216.py","PIVOT216.md","PivotCell.lean","cells216.py","cells.json",*cells216.SRC)
FULL = list(range(11))


def seek(box,meshes,packet):
    trace = []
    def test(pad):
        limits = [[hull(pair,pad) for pair in zip(x,y,strict=True)] for x,y in zip(*meshes,strict=True)]
        info = measure(box,limits,meshes,packet,FULL,True)
        trace.append(dict(padding=str(pad),**info))
        return info["status"]
    low,high = Q(0),Q(1,10**7)
    bottom,top = test(low),test(high)
    if bottom!="excluded" or top not in ("admits","mixed"):
        return dict(bracket=None,trace=trace)
    for _ in range(16):
        mid = (low+high)/2
        status = test(mid)
        if status=="excluded":
            low = mid
        elif status in ("mixed","admits"):
            high = mid
        else:
            break
    return dict(bracket=[str(low),str(high)],trace=trace)


def condition(packet):
    def bits(v):
        return sum(1<<i for i,y in enumerate(packet) if micro(Q(v["weights"][i]))==y)
    return bits


def lattice(padded,rows,packet):
    labels = {p:i for i,p in enumerate(cells216.LABELS[:11])}
    bits = condition(packet)
    rejected = [sum(1<<labels[p] for p in r["primes"]) for r in rows if r["status"]=="excluded"]
    witness = {k:{bits(v) for r in rows for v in r["points"] if v["verdict"]==k}
               for k in ("pass","fail")}
    counts = dict(mixed=0,excluded=0,unresolved=0)
    contrary = []
    for mask in range(1<<11):
        can_pass,can_fail = [any(m & mask==mask for m in witness[t]) for t in ("pass","fail")]
        excluded = any(m & mask==m for m in rejected)
        require(not (excluded and can_pass),"Contradictory regions")
        state = "excluded" if excluded else ("mixed" if can_pass and can_fail else "unresolved")
        counts[state] += 1
        expected = "mixed" if padded or not mask&1 else "excluded"
        if state!=expected:
            contrary.append(mask)
    return dict(counts=counts,contrary=contrary,known_exclusions=rejected,
                witnesses={k:sorted(v) for k,v in witness.items()})


def run(write):
    committed("cells")
    src = pins(*SRC)
    before = engine()
    laws = proof("PivotCell",("forget","pivot","mixed"))
    w,t = source()
    packet = check("eleven.json")["packets"][32]
    idx = check("weights.json")["rows"][32]["index"]
    raw, = [v["ratios"] for v in check("direct.json")["forms"] if v["index"]==idx]
    meshes = [[list(map(Q,p)) for p in m] for m in raw]
    original = check("cells.json")["rows"]
    ten,counts = {},{}
    for name,padded in ([("fixed",False),("padded",True)] if write else [("padded",True),("fixed",False)]):
        ten[name] = measure(w,t,meshes,packet,FULL[1:],padded)
        counts[name] = lattice(padded,[v for v in original if v["padded"]==padded]+[ten[name]],packet)
    effort = seek(w,meshes,packet)
    for name in ("fixed","padded"):
        print(name,ten[name]["status"],counts[name]["counts"],len(counts[name]["contrary"]),flush=True)
    limits = list(map(Q,effort["bracket"])) if effort["bracket"] else None
    print("Target uncertainty",limits and list(map(float,limits)),len(effort["trace"]),flush=True)
    receipt = audit([ten["fixed"],ten["padded"],*effort["trace"]])
    require(engine()==before,"FormalGen changed")
    finish("pivot.json",src,write,laws=laws,engine=before,arithmetic=receipt,ten=ten,counts=counts,effort=effort,
           narrow=bool(limits and 0<limits[0]<limits[1]<limits[0]+Q(1,10**10)),
           scope="Exact subset deductions from sufficient exclusions and actual witnesses for independent "
                 "coordinate intervals. Target padding allows any target vector in the expanded coordinate hull.")


if __name__=="__main__":
    run(options(__doc__).write)
