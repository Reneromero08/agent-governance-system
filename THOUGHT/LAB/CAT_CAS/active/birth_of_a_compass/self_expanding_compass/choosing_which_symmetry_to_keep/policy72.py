"""Select an actual instrument and decide when another plan pays for itself.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from pathlib import Path
import sys
import json

sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/"discovering_the_phase_law"))
from deploy71 import prepare,design
from rules72 import valid,arrange

PRICES = (1,8,64)
FEE = 2


def alternatives(u,g,layout,jump):
    q = len(g)
    plans = {"free":layout}
    # Fixed step means a single global translation works at every site.
    # Offsets are irrelevant to equality. Test the entire affine class.
    tried = 0
    for k in dict.fromkeys([jump%q,(-jump)%q,*range(q)]):
        f = [(k*t)%q for t in range(q)]
        tried += 1
        if valid(g,[(v+w)%q for v,w in zip(f,u,strict=True)]):
            plans["step"] = f
            break
    return plans,tried


def catalog(packet):
    u,g,f = packet["u"],packet["g"],packet["f"]
    q = len(g)
    maps,n = alternatives(u,g,f,packet["jump"])
    base = prepare(packet["task"])
    book = {}
    for name,rule in maps.items():
        c = [[(rule[t]+u[t]+g[t]*(t+d))%q for d in range(q)] for t in range(q)]
        book[name] = design(base,c)
    return dict(book=book,slopes=n,step=maps["step"][1] if "step" in maps else None,
                flat=int(len(set(g))==1))


def select(entry,policy):
    # Use the second plan only when indicated by the first plan's cost.
    # Unrequested plans are evaluated off policy for matched comparisons.
    menu = entry["book"]
    first,threshold = policy
    if first not in menu:
        first = "free"
    paid = [first]
    p = menu[first]
    if len(menu)>1 and (not p["ok"] or len(p["actions"])>=threshold):
        paid.append("free" if first=="step" else "step")
    key = min(paid,key=lambda k:(-menu[k]["ok"],len(menu[k]["actions"])))
    return key,paid


def cost(entry,policy,price):
    k,paid = select(entry,policy)
    p = entry["book"][k]
    return 1-p["ok"],FEE*len(paid)+price*len(p["actions"])


def fit(practice):
    policies = [(k,n) for k in ("free","step") for n in (7,6,5,4,3)]
    out = []
    for flag in (0,1):
        sample = [entry for entry in practice if entry["flat"]==flag and "step" in entry["book"]]
        assert sample
        for price in PRICES:
            def score(policy):
                costs = [cost(entry,policy,price) for entry in sample]
                return tuple(map(sum,zip(*costs)))
            best = min(policies,key=score)
            out.append([policies.index(best),len(sample),*score(best)])
    return out


def decode(ids,flag,price):
    i = ids[len(PRICES)*flag+PRICES.index(price)]
    return ("free" if i<5 else "step",7-i%5)


if __name__=="__main__":
    for line in sys.stdin:
        print(json.dumps(catalog(json.loads(line)),separators=(",",":")))
