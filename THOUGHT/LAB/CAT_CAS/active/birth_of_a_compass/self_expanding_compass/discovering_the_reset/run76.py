"""Lock the recovered programs before planning. Open test buttons only after plans.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B run76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
import sys
from hashlib import sha256
from time import monotonic
from source76 import prior,require,sources,seal,fetch,KEY,receiver,pack,unpack
from register69 import Register
from world76 import symmetric,sources as families,sample,digest
from score76 import grade

SEED = 761409


def run(mode):
    start = monotonic()
    locked = sources()
    base,h = prior.fetch("rule75")
    bank = Register()
    require(h==KEY and sha256(bank.origin).hexdigest()==base["register"]["original"],"lineage")
    bank.store.update(base["register"]["stream"])
    parent = bank.get(base["pages"])
    require(parent==base["fit"]["words"],"ancestor drift")
    cases = list(families(SEED))
    train = [sample(c) for c in cases]
    with receiver() as send:
        fit = send("fit",symmetric(5),train,parent[0])
        weak = send("fit",symmetric(5),[sample(c,True) for c in cases[::6]],parent[0])
        renamed = send("fit",symmetric(5),
                       [(x[::-1],[[99999-a for a in reversed(v)] for v in both])
                        for x,both in train],parent[0])
        raw = send("fit",symmetric(5),train,0)
    extract = lambda fits: [[rec["fit"] for rec in pair] for pair in fits]
    require(extract(fit)==extract(renamed),"label dependence")
    require(not any(any(pair) for pair in extract(weak)),"unjustified identification")
    tape = pack(fit)
    alphabet = sorted(set(tape))
    ids = bank.put(alphabet)
    pages = [ids[alphabet.index(b)] for b in tape]
    reg = bank.finish()
    seal("models76",dict(inputs=locked,fit=fit,register=reg,pages=pages,
                         observations=digest(train),twins=digest(renamed),weak=weak,
                         raw=extract(raw)),mode)
    models,k = fetch("models76")
    bank.store = models["register"]["stream"]
    decoded = {i:x for i,x in zip(ids,bank.get(ids),strict=True)}
    recovered = unpack([decoded[i] for i in models["pages"]],len(train))
    require(recovered==extract(fit) and bank.get(base["pages"])==parent,"retention")
    bank.check_parent()
    print("recovered",round(monotonic()-start,2),dict(bank.cost),flush=True)
    with receiver() as send:
        proposals = send("plans",symmetric(5)[0],
                         [(x,words) for (x,_),words in zip(train,recovered,strict=True)])
    require(sources()==locked,"design drift")
    seal("plans76",dict(parent=k,proposals=proposals,charges=dict(bank.cost)),mode)
    packet,j = fetch("plans76")
    require(packet["parent"]==k and packet["proposals"]==proposals,"plan drift")
    print("planned",round(monotonic()-start,2),flush=True)
    scores = [grade(c,p) for c,p in zip(cases,packet["proposals"],strict=True)]
    require(sources()==locked,"grade drift")
    seal("scores76",dict(parent=j,rows=scores),mode)
    print(mode,len(scores),"panels",round(monotonic()-start,2))


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
