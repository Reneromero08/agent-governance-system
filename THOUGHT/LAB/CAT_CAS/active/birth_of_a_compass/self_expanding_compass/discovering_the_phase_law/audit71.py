"""Score locks independently with deleted coordinates and inventory bounds.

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
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import product
from math import gcd
from pathlib import Path
import sys
import json

from sweep71 import CLOCKS,MOUNTS,devices,panels,REPEATS,school

HERE = Path(__file__).resolve().parent


def read(root,name):
    raw = (root/(name+".holo")).read_bytes()
    key = sha256(raw).hexdigest()
    assert (root/(name+".sha256")).read_text().strip()==key
    return json.loads(raw)["geometry"]["coordinates"],key


def locks():
    opened = []
    parent = None
    for name in ("school71","responses71","plans71","results71"):
        r,h = read(HERE,name)
        if parent:
            assert r["parent"]==parent
        opened.append(r)
        parent = h
    return opened


def archive71():
    sys.path.insert(0,str(HERE.parent/"learning_to_break_a_symmetry"))
    sys.path.insert(1,str(HERE.parent/"learning_from_its_own_discoveries"))
    from rig70 import archive,fresh,WIDTHS,COUNT
    from tally69 import records
    _,logs = records()
    laws = [bytes.fromhex(b["arms"]["student"]["prediction"]) for _,b,_ in logs]
    return list(archive(laws))+[fresh(d,i) for d in WIDTHS for i in range(COUNT)]


def separated(words):
    # Distance below three implies agreement on at least one of three
    # disjoint blocks. An exact comparison inside each bucket suffices.
    for k in range(3):
        buckets = defaultdict(list)
        for word in words:
            peers = buckets[word[k::3]]
            for peer in peers:
                if sum(x!=y for x,y in zip(peer,word))<3:
                    return False
            peers.append(word)
    return True


def check(task,spec,f,p,g):
    q,a,b = spec
    contacts = p["actions"]
    assert len(set(tuple(sorted(w)) for m,*w in contacts))==len(contacts)<=6
    base = []
    for row in task["x"]:
        active = []
        for kind,*w in contacts:
            at = sum(row[j]*q**(2-i) for i,j in enumerate(w))
            active.append((kind,task["t"][at]))
        for drift in range(q):
            extras = [f[(z+drift*a)%q]+drift*b if k else z+drift for k,z in active]
            base.append(bytes(v%q for v in [*(t+drift for t in row),*extras]))
    assert (separated(base)==g["ok"]==p["ok"] and g["contacts"]==len(contacts)
            and g["histories"]==len(base)*(1+(q-1)*len(base[0])))


def kernel(q,a,b,k):
    images = [((k*(u+a*d)+b*d)%q,(u+d)%q) for u,d in product(range(q),repeat=2)]
    size = gcd(k*(1-a)-b,q)
    assert set(Counter(images).values())=={size}
    return size


def full(task,spec):
    q,a,b = spec
    assert {tuple([t]*8) for t in range(q)}<=set(map(tuple,task["x"]))
    assert all(task["t"][(q*q+q+1)*t]==t for t in range(q))
    # If (t+d,t+a*d,b*d) collides no response can separate these
    # uniform rows. In this sweep the converse has a linear witness.
    available = {( (t+d)%q,(t+a*d)%q,(b*d)%q ) for t,d in product(range(q),repeat=2)}
    feasible = len(available)==q*q
    assert feasible==any(kernel(q,a,b,k)==1 for k in range(q))
    return feasible


def fixed_bounds():
    bound = nonlinear = 0
    for q in CLOCKS:
        linear = max(sum(kernel(q,a,b,k)==1 for a,b in MOUNTS) for k in range(q))
        # On even clocks the four (0,b) settings split by parity.
        # Inventory71 proves at most one parity can survive. At (-1,2)
        # the half-turn is hidden. (1,0) is always hidden.
        assert MOUNTS==((0,1),(0,-1),(0,2),(0,4),(-1,1),(-1,2),(1,0))
        if q%2==0:
            assert sum(range(q))==q//2*(q-1)
            assert (2*(q//2))%q==0
        cap = 3 if q%2==0 else 6
        assert linear==cap
        bound += REPEATS*linear
        nonlinear += REPEATS*cap
    print("fixed upper bounds linear/all",bound,nonlinear)
    return bound


def check_lessons(rows):
    counts = Counter()
    for i,row in enumerate(rows):
        defs = school(i)["gates"]
        assert row["primitive"]==0 and row["reversible"]["valid"]==0
        for name,word in row["words"].items():
            values = list(range(4))
            for j in word:
                values = [defs[j][v] for v in values]
            assert values==row["recovered"][name] and len(word)>1
            assert len({(v-t)%4 for t,v in enumerate(values)})==4
            if all((v-values[0])%4==2*t%4 for t,v in enumerate(values)):
                counts[name] += 1
    print("doubled",dict(counts),"first",rows[0]["words"],rows[0]["recovered"])
    return counts


def totals(rows,name):
    return [sum(o[name][k] for o in rows) for k in ("ok","contacts","histories")]


def main():
    school_lock,replies,plan_lock,results = locks()
    training = school_lock["lessons"]
    counts = check_lessons(training)
    choices = replies["choices"]
    plans = plan_lock["plans"]
    rows = results["rows"]
    assert len(rows)==len(plans)==448 and len(choices)==56 and len(training)==24
    caps = fixed_bounds()
    history = archive71()
    for j,task in enumerate(history):
        for key,f in training[j%24]["recovered"].items():
            check(task,(4,0,1),f,plans[j][key],rows[j][key])
    for key in ("stable","short","rich"):
        print("archive",key,totals(rows[:224],key))
    possible = 0
    recomposed = []
    by_mount = defaultdict(list)
    prices = Counter()
    for j,((q,a,b),pair) in enumerate(zip(devices(),choices,strict=True)):
        for k in ("transfer","erased"):
            prices[k] += pair[k]["tests"]
        if pair["transfer"].get("word") and all(t["miss"] for t in pair["both"]):
            recomposed.append((q,a,b))
        if (a,b)==(0,1):
            assert not pair["both"][0]["miss"]
            assert bool(pair["both"][1]["miss"])==(q%3==0)
        for i in range(REPEATS):
            n = REPEATS*j+i
            p,r = plans[224+n],rows[224+n]
            task = panels(q,i)
            ready = full(task,(q,a,b))
            possible += ready
            by_mount[a,b].append(r)
            for mode in ("transfer","erased"):
                assert pair[mode]["kind"]==("ready" if ready else "impossible")
                check(task,(q,a,b),pair[mode].get("table"),p[mode],r[mode])
            for mode,k in (("positive",2),("negative",-2),("2",2),("-2",-2),("0",0),("1",1)):
                action = p.get(mode,results["control_plans"][n].get(mode))
                check(task,(q,a,b),[k*t%q for t in range(q)],action,r[mode])
    fresh = rows[224:]
    keys = ("transfer","erased","positive","negative","0","1")
    for name in keys:
        print("fresh",name,totals(fresh,name))
    for mount,v in by_mount.items():
        print("mount",mount,[totals(v,key)[0] for key in keys])
    print("candidates",dict(prices),"feasible",possible,"recompositions",recomposed)
    print("verified histories",sum(x["histories"] for row in rows for x in row.values()))
    print("register",school_lock["weights"]["charges"])
    a,b = (totals(fresh,k)[0] for k in keys[:2])
    print("hypotheses",counts["stable"]==24 and totals(rows[:224],"stable")[0]==224,
          "extension checked",bool(recomposed and a>caps and 100*a>=95*possible),
          a>=b and prices["transfer"]<prices["erased"])


if __name__=="__main__":
    main()
