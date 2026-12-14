"""Repair a second loss of access using the frozen Reader 38 decision itself.

FRAME: bridge
CONSTRUCTION INPUTS: cold program, conflicting historical verdicts, one opaque binary port and zero
VERIFICATION INPUTS: distinct operation namespaces, future panels, product laws and unavailable controls
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs

The adapter builder may compose any two binary calls with reuse of x,
y or blank. It has no arithmetic, tags, target operation table or offset.
The fixture gives a consistent port per row. Orientation is fixed per
session, offset and symbol names change per row. Preserve the policy and
select among consistent expressions by length then bytes. Test on fresh
panels 500..531, fresh hard pairs, and exhaustive operation tables for
new moduli. Neither pre-shifted sums nor teacher calls are available to
the builder. Record failure if no term remains.
"""
from random import Random
import sys

from sensor import require, observe, view
from history38 import channel, pool, make, read, SCORED
from inherit38 import seal, ident, source
from test38 import MODEL, cold

RAW = (0,1,3)


def terms(k):
    if not k:
        return [(i,) for i in range(3)]
    return [a+b+(3,) for j in range(k) for a in terms(j) for b in terms(k-1-j)]


def adapter(word, device):
    def run(x,y):
        values = (x,y,0)
        stack = []
        for a in word:
            if a==3:
                b = stack.pop()
                stack[-1] = device(stack[-1],b)
            else:
                stack.append(values[a])
        return stack[0]
    return run


def fit(code, examples):
    # This function only gets handles, one binary port, and a paid bit.
    # Trigger on the first failed prediction of the previously reliable rule.
    universe = [w for i in range(3) for w in terms(i)]
    surviving = [RAW]
    trigger = None
    trace, charged = [], 0

    def agrees(word, j):
        nonlocal charged
        row, op, label = examples[j]
        old = op.calls
        ans = observe(code, row, adapter(word,op))
        charged += op.calls-old
        return ans==label

    for i in range(len(examples)):
        if trigger is None:
            if agrees(RAW,i):
                continue
            trigger = i
            surviving = universe
            indices = [i]+list(range(i))
        else:
            indices = [i]
        for j in indices:
            n = len(surviving)
            surviving = [w for w in surviving if agrees(w,j)]
            if len(surviving)<n:
                trace.append([j,n,len(surviving)])
            if not surviving:
                break
        if not surviving:
            break
    return dict(trigger=trigger, possible=len(universe), survivors=surviving, paid=charged,
                changes=trace, selected=min(surviving,key=lambda w:(len(w),w)) if surviving else None)


def wiring(row, q, kind, seed):
    # The value of u is private to this row. A decoy ignores its second input.
    u = Random(seed).randrange(1,q if q else 128)
    def raw(a,b):
        if kind=="original":
            return (a+b)%q if q else a^b
        if kind=="blind":
            return (a+u)%q if q else a^u
        if kind=="right":
            a,b = b,a
        return (a-b+u)%q if q else a^b^u
    return channel(row,raw,seed+107000)


def practice(reader):
    logs = read("allocation.holo",SCORED)["panels"]
    paid = []
    for name in ("shift5","graph","clock"):
        for record in logs[name]:
            p = make(name,record["index"])
            rows = pool(p.offers,p.q,reader)
            require(ident(rows)==record["pool"], "pool mismatch")
            for j,tag,_ in record["arms"]["reward"]["log"]:
                paid.append((rows[j],p.q,tag is not None))
    return paid


def train(mode, pair=None):
    reader, code = pair or cold()
    archive = practice(reader)
    runs = {}
    for k,kind in enumerate(("original","blind","left","right")):
        examples = [(*wiring(row,q,kind,7700000+i+2000*k),truth)
                    for i,(row,q,truth) in enumerate(archive)]
        runs[kind] = fit(code,examples)
        print(kind, runs[kind],flush=True)
    require(runs["original"]["trigger"] is None, "spurious update")
    require(runs["blind"]["selected"] is None, "accepted blind interface")
    return seal("adapters.holo",mode,dict(runs=runs,model=MODEL,
                   practice=ident([(view(r),b) for r,q,b in archive]),
                   sources=source("rewire.py","sensor.py","test38.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]), "record or check")
    train(sys.argv[1])
