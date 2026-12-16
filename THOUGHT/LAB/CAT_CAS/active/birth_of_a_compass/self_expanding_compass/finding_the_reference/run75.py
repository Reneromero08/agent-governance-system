"""Fit on anonymous toy pairs, recover pages, lock all plans, then grade.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
"""
from hashlib import sha256
import sys
from source75 import prior,KEY,sources,require,seal,fetch
from register69 import Register
from panels75 import stamp,practice,cases
from construct75 import receiver,construct
from score75 import score

SEED = 752869


def run(mode):
    lock = sources()
    old,h = prior.fetch("study74")
    ancestor,k = prior.prior.prior.fetch("learner72")
    bank = Register()
    require(h==KEY and k==prior.prior.KEY and
            sha256(bank.origin).hexdigest()==old["register"]["original"],"lineage")
    bank.store.update(old["register"]["stream"])

    def reopen():
        data = bank.get(ancestor["pages"])
        program = [a-2 for a in data[:3]]+data[3:]
        require(program==ancestor["study"]["rule"]+ancestor["study"]["recipe"],"calibration")
        require([a-1 for a in bank.get(old["pages"])]==old["report"]["weights"],"old page")
        return program

    reopen()
    data = practice()
    with receiver() as send:
        learnt = send("fit",*data)
    pages = bank.put(learnt["words"])
    require(bank.get(pages)==learnt["words"],"installation")
    reg = bank.finish()
    seal("rule75",dict(inputs=lock,data=stamp(data),fit=learnt,pages=pages,register=reg),mode)
    packet,h = fetch("rule75")
    require(packet["inputs"]==lock and packet["register"]==reg,"fit drift")
    bank.store = packet["register"]["stream"]
    program = reopen()
    rule = bank.get(packet["pages"])
    require(rule==learnt["words"],"recovery")
    bank.check_parent()
    with receiver() as send:
        records = [construct(key,SEED,program,rule,send) for key in cases(SEED)]
    require(sources()==lock,"constructor drift")
    seal("plans75",dict(parent=h,rows=records,charges=dict(bank.cost)),mode)
    choices,j = fetch("plans75")
    require(choices["parent"]==h and choices["rows"]==records,"plans")
    answers = [score(row,SEED,program) for row in choices["rows"]]
    require(sources()==lock,"grader drift")
    seal("scores75",dict(parent=j,rows=answers),mode)
    print("checked",len(answers),learnt)


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
