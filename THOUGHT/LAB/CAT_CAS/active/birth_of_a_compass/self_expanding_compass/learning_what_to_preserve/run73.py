"""Reopen real pages, seal both choices before testing, replay all locked plans.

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
import sys
from hashlib import sha256
from source73 import prior,sources,KEY,fetch,seal,require
from register69 import Register
from worlds73 import keys,draw,TEST,SEED
from train73 import call,practice,stamp
from matrix73 import Universe
from menu73 import menu,policy_input,MODES
from policy73 import route
from score73 import score


def predict(parent,rule):
    for key in keys(TEST,16,SEED):
        world = draw(*key,SEED,parent)
        universe = Universe(world)
        entry = dict(key=list(key),world=stamp(world),lost=universe.failed.bit_count(),
                     index=rule,picks={})
        if universe.failed:
            offers,charges = {},{}
            for mode in MODES:
                offers[mode],charges[mode] = menu(universe,mode,rule)
            entry.update(charges=charges,menus={m:stamp(v) for m,v in offers.items()})
            yield entry,offers
        else:
            yield entry,{}


def choose_all(parent,rule,index):
    entries = list(predict(parent,rule))
    visible = [{m:policy_input(rows) for m,rows in offers.items()} for _,offers in entries if offers]
    choices = iter(call(index,visible))
    for entry,offers in entries:
        if offers:
            picked = next(choices)
            for p,ids in picked.items():
                assert len(ids)==len(set(ids))<=2
                entries_for_mode = offers[route(p)]
                entry["picks"][p] = [[i,list(entries_for_mode[i][:2])] for i in ids]
    assert next(choices,None) is None
    return [entry for entry,_ in entries]


def run(mode):
    lock = sources()
    bank = Register()
    old,h = prior.fetch("learner72")
    require(h==KEY and sha256(bank.origin).hexdigest()==old["weights"]["original"],"lineage")
    bank.store.update(old["weights"]["stream"])
    def read_parent():
        code = bank.get(old["pages"])
        return [i-2 for i in code[:3]]+code[3:]
    parent = read_parent()
    require(parent==old["study"]["rule"]+old["study"]["recipe"],"parent")
    learnt = practice(parent)
    program = [learnt["fit"]["index"],learnt["policy"]["policy"]]
    pages = bank.put(program)
    require(bank.get(pages)==program,"read")
    weights = bank.finish()
    seal("learning73",dict(inputs=lock,weights=weights,pages=pages,**learnt),mode)
    saved,h = fetch("learning73")
    require(saved["inputs"]==lock and saved["weights"]==weights,"packet")
    bank.store = saved["weights"]["stream"]
    restored = read_parent()
    code = bank.get(saved["pages"])
    require(code==program and parent==restored,"restoration")
    bank.check_parent()
    print("frozen",learnt,flush=True)
    choices = choose_all(restored,*code)
    require(lock==sources(),"changed sources")
    seal("choices73",dict(parent=h,rows=choices,charges=dict(bank.cost)),mode)
    challenge,j = fetch("choices73")
    require(challenge["parent"]==h and stamp(challenge["rows"])==stamp(choices),"choice lock")
    scores = []
    for key,row in zip(keys(TEST,16,SEED),challenge["rows"],strict=True):
        assert list(key)==row["key"]
        scores.append(score(key,row,restored))
    require(lock==sources(),"source drift")
    seal("scores73",dict(parent=j,rows=scores),mode)
    print("assessed",len(scores),"initial misses",sum(bool(r["start"]) for r in scores))


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
