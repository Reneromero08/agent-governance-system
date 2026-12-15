"""Black-box composition, translation tests and transfer. No power catalogue.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from collections import deque
import json
import sys


def run_word(gates,word):
    f = tuple(range(len(gates[0])))
    for i in word:
        f = tuple(gates[i][z] for z in f)
    return f


def clash(grid,f):
    # Evidence for failure is two distinct calibration cases whose
    # old and new symbols BOTH coincide.
    seen = {}
    for j,(u,out,raw) in enumerate(grid):
        pair = raw,out[f[u]]
        if pair in seen:
            return [seen[pair],j]
        seen[pair] = j
    return []


def blind(grid):
    # A stronger certificate, valid even for an arbitrary deterministic
    # table. Same raw, same input, same output for every possible image.
    seen = {}
    for j,(u,out,raw) in enumerate(grid):
        key = raw,u,tuple(out)
        if key in seen:
            return [seen[key],j]
        seen[key] = j
    return []


def compose(task):
    q,gates,grid = task["q"],task["gates"],task["grid"]
    unit = tuple(range(q))
    found = {unit:[]}
    queue = deque([unit])
    good = []
    while queue:
        f = queue.popleft()
        if not clash(grid,f):
            good.append(f)
        for i,g in enumerate(gates):
            h = tuple(g[v] for v in f)
            if h not in found:
                found[h] = found[f]+[i]
                queue.append(h)
    # Prefer predictable changes under translation, then more distinct
    # outputs for the same input reference. No desired rate of change.
    def change(f):
        return len({(v-f[j-1])%q for j,v in enumerate(f)})
    def value(f):
        return change(f),-len(set(f)),len(found[f]),found[f]
    out = dict(functions=len(found),edges=len(found)*len(gates),valid=len(good),
               primitive=sum(len(found[f])<=1 for f in good))
    if good:
        choices = dict(stable=min(good,key=value),short=good[0],
                       rich=min(good,key=lambda f:-len(set(f))))
        out["words"] = {k:found[f] for k,f in choices.items()}
    return out


def lifts(curve,q):
    # Extend an empirical uniform step to both signed representatives
    # strictly between -n and n. Remove any constant output origin.
    n = len(curve)
    differences = {(v-curve[j-1])%n for j,v in enumerate(curve)}
    if len(differences)!=1:
        return []
    step, = differences
    rules = []
    for h in (step,step-n):
        if abs(h)>=n:
            continue
        f = [0]
        for _ in range(1,q):
            f.append((f[-1]+h)%q)
        rules.append((h,tuple(f)))
    return rules


def search(task,starts):
    grid,q = task["grid"],task["q"]
    evidence = blind(grid)
    if evidence:
        return dict(kind="impossible",witness=evidence,tests=0,misses=[])
    base = tuple(range(q))
    queue = deque()
    seen = set()
    for tag,f in starts+[("raw",base)]:
        if f not in seen:
            queue.append((tag,f,[]))
            seen.add(f)
    misses = []
    while queue:
        name,f,word = queue.popleft()
        collision = clash(grid,f)
        if not collision:
            return dict(kind="ready",origin=name,word=word,table=list(f),
                        tests=1+len(misses),misses=misses)
        misses.append(collision)
        for k,g in enumerate(task["mix"]):
            new = tuple(g[v][j] for j,v in enumerate(f))
            if new not in seen:
                queue.append((name,new,word+[k]))
                seen.add(new)
    return dict(kind="unresolved",tests=len(misses),misses=misses)


def choose(data):
    task = data["bench"]
    starts = lifts(data["memory"],task["q"])
    return dict(transfer=search(task,starts),erased=search(task,[]),
                both=[dict(step=h,table=list(f),miss=clash(task["grid"],f)) for h,f in starts])


if __name__=="__main__":
    jobs = {"compose":compose,"choose":choose}
    for line in sys.stdin:
        print(json.dumps(jobs[sys.argv[1]](json.loads(line)),separators=(",",":")))
