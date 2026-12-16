"""After locking both choices, measure the whole-bank ceilings and replay substitutions.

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
from itertools import combinations
from worlds73 import SEED,draw
from matrix73 import Universe,deficits,bits
from menu73 import menu,MODES,RACK
from policy73 import route
from train73 import stamp
from grade72 import physical


def witness(U,pi,wires,index):
    # Construct an actual common received word for two different worlds.
    q = U.q
    task = U.world["task"]
    z,g = U.z[list(pi)].tolist(),U.g.tolist()
    def word(a,d):
        row = task["x"][a]
        out = [(x+d)%q for x in row]
        for k in wires:
            flag,i,j,l = U.bank[k]
            t = task["t"][(row[i]*q+row[j])*q+row[l]]
            out.append(((z[t]+g[t]*(t+d)) if flag else t+d)%q)
        return out
    a,d,b,e = U.absolute(index)
    x,y = word(a,d),word(b,e)
    diff = [i for i in range(len(x)) if x[i]!=y[i]]
    assert (a,d)!=(b,e) and len(diff)<=2
    shared = list(x)
    if diff:
        shared[diff[0]] = y[diff[0]]
    assert all(sum(u!=v for u,v in zip(w,shared,strict=True))<=1 for w in (x,y))
    return [a,d,b,e,shared]


def full_bank(U,pi):
    slots = U.columns(pi,range(12))
    best = min(deficits((slots[i] for i in w),U.single,U.double).bit_count() for w in U.arrays)
    if U.world["fallback"]:
        best = min(best,U.losses(pi,RACK).bit_count())
    return best


def audit_menu(U,rows):
    # All alternatives retained by the sample planner, not all q! tables.
    losses = [U.losses(pi,w) for pi,w,*_ in rows]
    assert all(v is not None for v in losses)
    good = Counter()
    seen = {}
    tie = None
    for i,(row,loss) in enumerate(zip(rows,losses,strict=True)):
        pi,w,t,c,*_ = row
        if not loss:
            good["both" if t and c else "table" if t else "wiring"] += 1
        else:
            j = seen.setdefault(loss.bit_count(),i)
            if tie is None and not (loss&losses[j]):
                tie = [j,i,loss.bit_count()]
    return dict(solutions=dict(good),disjoint=tie)


def score(key,entry,parent):
    U = Universe(draw(*key,SEED,parent))
    assert stamp(U.world)==entry["world"] and U.failed.bit_count()==entry["lost"]
    scored = dict(events=0,verified=0,solved={},checks={},first=list(U.first),
                  history=U.history,start=entry["lost"],pairs=U.n)
    seen = {}
    def grade(pi,w):
        if (pi,w) not in seen:
            miss = U.losses(pi,w)
            cost = int(pi!=U.id)+len(set(w)-set(U.first))
            task = U.world["task"]
            u,g,z = U.world["device"]
            f = [(z[j]-u[i])%U.q for i,j in enumerate(pi)]
            plan = dict(actions=[U.bank[j] for j in w],ok=int(not miss))
            result = physical(task,(u,g),f,plan)
            scored["verified"] += 1
            scored["events"] += result["events"]
            tag = str(len(seen))
            data = dict(ok=result["ok"],lost=miss.bit_count(),changed=cost,
                        old=(miss&U.failed).bit_count(),new=(miss&~U.failed).bit_count(),
                        table=int(pi!=U.id),wires=int(w!=U.first),mask=stamp(str(hex(miss))))
            if miss:
                data["witness"] = witness(U,pi,w,next(bits(miss)))
            scored["checks"][tag] = data
            seen[pi,w] = tag
        return seen[pi,w]
    scored["initial"] = grade(U.id,U.first)
    if not U.failed:
        assert not entry["picks"]
        return scored
    scored["best_frozen"] = full_bank(U,U.id)
    if U.world["fallback"]:
        scored["adapter"] = grade(U.id,RACK)
    scored["menus"] = {}
    for mode in MODES:
        rows,charges = menu(U,mode,entry["index"])
        assert stamp(rows)==entry["menus"][mode] and charges==entry["charges"][mode]
        scored["menus"][mode] = audit_menu(U,rows)
        for p,selected in entry["picks"].items():
            if route(p)==mode:
                ids = []
                for i,(perm,wires) in selected:
                    pi,w = tuple(perm),tuple(wires)
                    assert rows[i][:2]==(pi,w)
                    ids.append(grade(pi,w))
                scored["solved"][p] = ids
    return scored
