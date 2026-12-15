"""Choose an intervention and compare with matched counterfactuals.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter
from random import Random
import numpy as np
from source66 import digest,require
from geometry66 import sites,detect,propose,balance,random_edit
from search66 import trial,boost
from school66 import choose
from plan65 import prepare
from replay65 import replay

ARMS = ("self","weight","shuffle","peak","six","balance","random","gatePeak",
        "gateSix","gateBalance","gateShuffle","wider")
MAX_EDITS = 3
SCALE = 16


def matrix(code):
    return np.asarray([code["base"],code["edit"]],dtype=np.int8).T


def decide(W,D,k,code,rank,law,engine,lut):
    original = digest([W,D,k])
    m,n = 2*len(W),len(D)
    bits = sites(W,D)
    gains = matrix(code)
    history = {}
    audit = Counter()
    bad = detect(bits,D,gains,law,audit)
    cache = {}

    def apply(Q,alpha=None,rule="learn",width=3):
        require(len(Q)==n and all(sorted(x)==sorted(y) for x,y in zip(D,Q,strict=True)),
                "support changed")
        changes = [[j,list(x)] for j,(x,y) in enumerate(zip(Q,D)) if tuple(x)!=tuple(y)]
        require(len(changes)<=MAX_EDITS,"edit budget")
        name = digest([changes,alpha,rule,width])
        if name in cache:
            return name
        buf = prepare(W,Q,code)
        z,tree,tag,loss = trial(engine,buf,m,n,k,rank,law,alpha,rule,width)
        outcome = replay(lut,W,Q,k,z["ref"],tree,0,"full") if z["ok"] else {}
        cache[name] = dict(changes=changes,policy=rule,width=width,weights=digest(alpha),
                           loss=digest(loss),plan=tag,work=z,deployed=outcome)
        history[name] = loss
        return name

    first = apply(D)
    done = bool(cache[first]["work"]["ok"])
    volume = m*(4+3*k)>4**k
    require(not (done and (bad or volume)),"conflicting certificates")
    prior = dict(menu=original,m=m,n=n,k=k,bad=bad,scan=audit,first=first,plans=cache)
    if done or volume:
        return dict(prior,decision="keep" if done else "volume",arms={a:first for a in ARMS})
    losses = history[first]
    deficit = sum(row[-1] for row in bad)
    edit = choose(law,deficit)
    work = Counter()
    Q,edits,remaining = propose(bits,D,gains,law,bad,work,MAX_EDITS) if edit else (D,[],[])
    weights = boost(losses,SCALE)
    if edit:
        # The old image is still intact. A stalled diagnostic cannot
        # authorize an incomplete tree for deployment.
        selected = None if remaining else apply(Q)
        decision = "stalled" if remaining else "edit"
    else:
        selected = apply(D,weights)
        decision = "search"
    # Commit the decision in memory before constructing any rival.
    stamp = digest([original,decision,edits,weights,selected])
    rng = Random(int(original,16))
    shuffled = list(weights)
    rng.shuffle(shuffled)
    incidence = Counter()
    length = max(1,len(edits)) if edit else MAX_EDITS
    balanced = balance(D,length,incidence)
    random = random_edit(D,rng,length)
    arms = dict(self=selected,weight=apply(D,weights),shuffle=apply(D,shuffled),
                peak=apply(D,rule="peak"),six=apply(D,rule="six"),balance=apply(balanced),
                random=apply(random),wider=apply(D,width=9))
    # Fixed certificate gates may use the same successful or failed
    # edit proposal. They never get to choose after observing the grade.
    for a in ("Peak","Six","Shuffle"):
        arms["gate"+a] = selected if bad else arms[a.lower()]
    arms["gateBalance"] = arms["balance"] if bad else arms["peak"]
    require(set(arms)==set(ARMS) and stamp==digest([original,decision,edits,weights,selected]),
            "decision changed")
    require(not bad or all(not cache[arms[a]]["work"]["ok"]
                           for a in ("weight","peak","six","wider","shuffle")),"collision")
    require(original==digest([W,D,k]),"input mutation")
    return dict(prior,decision=decision,stamp=stamp,edits=edits,remaining=remaining,arms=arms,
                proposal=work,incidence=incidence,nonzero=sum(bool(x) for x in losses),
                changed_weights=sum(x!=1 for x in weights),max_loss=max(losses))


def stats(row,a):
    entry = row["arms"][a]
    plans = row["plans"]
    base = plans[row["first"]]
    final = plans.get(entry)
    ok = bool(final and final["work"]["ok"])
    obs = final["deployed"] if ok else {}
    retry = final and entry!=row["first"]
    work = Counter(base["work"])
    if retry:
        work.update(final["work"])
    return Counter(cases=1,ok=int(ok),old=base["work"]["ok"],calls=1+int(bool(retry)),
                   changed=len(final["changes"]) if retry else 0,
                   rollback=int(bool(retry) and not ok),empty=int(entry is None),
                   labels=work["labels"]+work["extra"],tests=work["tests"],visits=work["visits"],
                   exposed=work["exposed"],nodes=work["nodes"],copies=work["copies"],
                   raw=work["values"],solved_messages=obs.get("clean",0),
                   events=obs.get("events",0),contacts=obs.get("contacts",0),
                   anchor=obs.get("anchor",0),later=obs.get("later",0),
                   clean_contacts=obs.get("clean_contacts",0),
                   localized=obs.get("located",0),exhausted=work["exhausted"])
