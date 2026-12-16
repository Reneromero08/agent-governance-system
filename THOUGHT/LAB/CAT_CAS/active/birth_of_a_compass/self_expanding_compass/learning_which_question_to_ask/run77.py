"""Learn, seal the code, seal the new questions, then open the transcript tests.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B run77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from hashlib import sha256
from random import Random
from time import monotonic
import sys
from source77 import prior,KEY,receiver,seal,fetch,sources,digest,require
from register69 import Register
from banks77 import training,instruments,encode,public_cases,paths
from grade77 import check,binary_test,witness

SEED = 7715169


def transfer(send,info,width,f,program,seed):
    answer = send("propose",encode(info,width,f),program)
    permutation = list(range(len(info)))
    Random(seed).shuffle(permutation)
    twin = send("propose",encode(info[permutation][:,permutation],width,f),program)
    # Match both directions up to the arbitrary names.
    pairs = set(zip([answer["question"][i] for i in permutation],twin["question"],strict=True))
    equivariant = len(pairs)==len(set(answer["question"]))==len(set(twin["question"]))
    return dict(plan=answer,relabelled=equivariant and answer["keep"]==twin["keep"])


def run(mode):
    start = monotonic()
    locked = sources()
    parent,h = prior.fetch("models76")
    bank = Register()
    require(h==KEY and sha256(bank.origin).hexdigest()==parent["register"]["original"],"lineage")
    bank.store.update(parent["register"]["stream"])
    slots = sorted(set(parent["pages"]))
    old = dict(zip(slots,bank.get(slots),strict=True))
    pairs = prior.unpack([old[i] for i in parent["pages"]],len(parent["fit"]))
    require(pairs==[[w["fit"] for w in pair] for pair in parent["fit"]],"old model")
    train = training()
    with receiver() as send:
        fit = send("train",train)
    pages = bank.put(fit["program"])
    reg = bank.finish()
    seal("policy77",dict(inputs=locked,fit=fit,register=reg,pages=pages,training=digest(train)),mode)
    rule,k = fetch("policy77")
    bank.store = rule["register"]["stream"]
    program = bank.get(rule["pages"])
    require(program==fit["program"] and bank.get(slots)==[old[i] for i in slots],"retention")
    bank.check_parent()
    print("recovered",round(monotonic()-start,2),dict(bank.cost),fit,flush=True)
    decks = list(instruments([w for pair in pairs for w in pair],SEED))
    cases = list(public_cases(decks))
    with receiver() as send:
        plans = [transfer(send,x,m,f,program,SEED+i) for i,(_,x,m,f) in enumerate(cases)]
    require(sources()==locked,"proposal drift")
    seal("questions77",dict(parent=k,decks=digest(decks),charges=dict(bank.cost),plans=plans),mode)
    packet,j = fetch("questions77")
    require(packet["parent"]==k and packet["plans"]==plans,"proposals")
    grades = []
    with receiver() as send:
        for (tag,x,m,f),item in zip(cases,packet["plans"],strict=True):
            plan = item["plan"]
            result = check(x,m,f,plan)
            result.update(tag=tag,relabelled=item["relabelled"])
            if tag[0]=="group":
                b = decks[tag[1]]
                actual = binary_test(b["rows"],m,f,plan,send)
                result.update(actual=actual,env=b["kind"],arity=b["width"],attempts=b["attempts"])
            elif plan["challenge"]:
                result["shared"] = witness(*paths(*tag[1:]),f,*plan["challenge"])
            grades.append(result)
    require(sources()==locked,"grade drift")
    seal("scores77",dict(parent=j,rows=grades),mode)
    print(mode,len(grades),"panels",round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
