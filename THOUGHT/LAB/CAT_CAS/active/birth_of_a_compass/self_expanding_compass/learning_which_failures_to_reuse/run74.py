"""Learn on small clocks, seal the rankings, then verify on an independent stream.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
import sys
from hashlib import sha256
from source74 import prior,sources,KEY,fetch,seal,require
from register69 import Register
from panel74 import Panel,keys,TEST,N,SEED,stamp
from orbits74 import Cuts
from blind74 import call,practice,slate,observed
from rank74 import FIXED,select
from score74 import score,FIELDS,ARMS


def predict(batch,seed,parent,rule,weights):
    records = []
    for key in batch:
        P = Panel(key,seed,parent,rule)
        C = Cuts(P)
        r = dict(key=list(key),public=stamp(P.u.world))
        if P.u.failed:
            ids = slate(P,C)
            r.update(ids=ids,features=observed(C,ids))
        records.append(r)
        P.close()
        C.close()
    cases = [r for r in records if "features" in r]
    data = [r["features"] for r in cases]
    choices = {k:select(data,w) for k,w in FIXED.items()}
    choices["learned"] = call(weights,data)
    for i,r in enumerate(cases):
        r["choice"] = {k:values[i] for k,values in choices.items()}
    return records


def run(mode):
    lock = sources()
    bank = Register()
    old,h = prior.fetch("learning73")
    ancestor,key = prior.prior.fetch("learner72")
    require(key==prior.KEY and h==KEY and sha256(bank.origin).hexdigest()==
            old["weights"]["original"],"lineage")
    bank.store.update(old["weights"]["stream"])

    def read():
        data = bank.get(ancestor["pages"])
        rule,route = bank.get(old["pages"])
        require(rule==old["fit"]["index"] and route==old["policy"]["policy"],"73")
        config = [a-2 for a in data[:3]]+data[3:]
        require(config==ancestor["study"]["rule"]+ancestor["study"]["recipe"],"72")
        return config,rule

    parent,rule = read()
    report = practice(parent,rule)
    words = [a+1 for a in report["weights"]]
    pages = bank.put(words)
    require(bank.get(pages)==words,"write")
    register = bank.finish()
    seal("study74",dict(inputs=lock,report=report,pages=pages,register=register),mode)
    learnt,h = fetch("study74")
    require(learnt["inputs"]==lock and learnt["register"]==register,"training")
    bank.store = learnt["register"]["stream"]
    restored,op = read()
    weights = [a-1 for a in bank.get(learnt["pages"])]
    require(restored==parent and op==rule and weights==report["weights"],"read")
    bank.check_parent()
    batch = keys(TEST,N,SEED)
    records = predict(batch,SEED,restored,op,weights)
    require(sources()==lock,"input drift")
    seal("choices74",dict(parent=h,rows=records,charges=dict(bank.cost)),mode)
    choices,j = fetch("choices74")
    require(choices["parent"]==h and choices["rows"]==records,"choices")
    scores = [score(k,restored,op,weights,r) for k,r in zip(batch,choices["rows"],strict=True)]
    require(sources()==lock,"scoring drift")
    seal("scores74",dict(parent=j,fields=list(FIELDS),arms=list(ARMS),rows=scores),mode)
    print("checked",len(scores),sum(bool(r["initial"]) for r in scores),report)


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
