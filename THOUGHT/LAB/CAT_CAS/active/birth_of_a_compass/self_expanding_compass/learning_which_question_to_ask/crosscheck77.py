"""Independent replay of the adversarial panel using direct permutations.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B crosscheck77.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent


def load(fn):
    return json.loads((HERE/fn).read_bytes())


def audit():
    for prefix in ("wave_","return_","repair_"):
        name = prefix+"questions77.json"
        score = load(prefix+"scores77.json")
        assert sha256((HERE/name).read_bytes()).hexdigest()==score["parent"]
        for f,h in load(name)["inputs"].items():
            assert sha256((HERE/f).read_bytes()).hexdigest()==h
    data = load("invariant77.json")
    assert sha256((HERE/"invariant77.json").read_bytes()).hexdigest()==(
        "6e17395813fcc584c5e40fb15400b84b090e84a2aa6ecd4668b412f3f4994b3c")
    assert sha256((HERE/"repair_questions77.json").read_bytes()).hexdigest()==data["parent"]
    design = load("repair_questions77.json")
    game = load("return_questions77.json")["plans"]
    material = load("../discovering_the_reset/plans76.holo")["geometry"]["coordinates"]["proposals"]
    tests = []
    names = list(permutations(range(5)))
    perm = np.array(names)
    backwards = np.argsort(perm,axis=1)
    a,b = perm[:,None,:],perm[None,:,:]
    signals = (None,a,b,backwards[None,:,:],backwards[:,None,:])
    for proposal in data["rows"]:
        i,r = proposal["case"],proposal["option"]
        item = design["data"][design["indices"].index(i)]["records"][r]
        assert item["decoder"]==[1,0] and game[i]["question"]==[0,0,1]
        bad = np.zeros((120,120),dtype=np.uint8)
        for law in material[i]["laws"]:
            def observe(moves):
                # Apply each letter to all five points directly.
                seq = [letter for port in law for k,letter in moves if k==port]
                state = np.arange(5)[None,None,:]
                for letter in reversed(seq):
                    state = np.take_along_axis(signals[letter],state,axis=-1)
                return state
            x,y = (observe(m) for m in item["moves"])
            bad += np.all(x==y,axis=-1)!=np.eye(120,dtype=bool)
        assert int(bad.sum())==proposal["errors"][2]
        tests.append(bad!=0)
    table = np.asarray(tests).reshape(len(tests),-1).T
    candidates = np.unique(table,axis=0)
    assert len(candidates)==data["optimum"]["patterns"]
    choice = [120*i+j for i,j in data["optimum"]["panel"]]
    goal = table.any(axis=0)
    assert np.array_equal(table[choice].any(axis=0),goal)
    # Use the full set of failure patterns. A forced choice branches
    # only on tests exposing a particular as-yet unseen bad plan.
    masks = {int.from_bytes(np.packbits(row,bitorder="little"),"little") for row in candidates}
    target = int.from_bytes(np.packbits(goal,bitorder="little"),"little")
    from functools import lru_cache
    @lru_cache(None)
    def solve(todo):
        if not todo:
            return 0
        anchor = todo&-todo
        return 1+min(solve(todo&~m) for m in masks if m&anchor)
    assert solve(target)==len(choice)
    print("independent panel check",table.shape,"bad",goal.sum(),"minimum",solve(target))
    assert all(not hit for hit,plan in zip(goal,data["rows"],strict=True) if plan["learned"])
    # Verify every group of reported independent scores.
    stats = Counter()
    for v in load("wave_scores77.json")["results"]:
        assert v["valid"] and v["optimal"] and v["challenge"]
        assert v["used"]==v["width"]==v["min"] and v["actual"]==v["n"]
    for d,s in zip(game,load("return_scores77.json")["rows"],strict=True):
        assert d["won"]==s["bound"]["cap"] and not s["stats"]["undecoded"]
        stats.update(s["stats"])
    print("initial deployment",dict(stats))
    print("all tied plans",len(tests),"failed by set",Counter(
        tuple(bool(k) for k in row["errors"]) for row in data["rows"]))


if __name__=="__main__":
    audit()
