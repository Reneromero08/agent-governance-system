"""Collect disjoint experiments and journal discovered coordinates.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run80.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge exclusions and locate counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
import json
from pathlib import Path
import sys
from reader80 import experiment
from run79 import scene,capture,save,local,parent,Register,require

BANKS = dict(arbitrary80=791100,interaction80=792100,dense80=793100)
ARMS = ("local","plain","flip","random","ambiguity","coverage")


def collect():
    trials = {}
    for name,start in BANKS.items():
        panel = []
        for seed in range(start,start+32):
            world,order = scene(seed)
            rows = capture(world,order[:16])
            access = dict(capture(world,order[16:192]))
            logs = {arm:experiment(rows,order[16:192],access.__getitem__,arm)
                    for arm in ARMS}
            panel.append(dict(seed=seed,logs=logs))
        trials[name]=panel
        print("collected",name,flush=True)
    return trials


def witnesses(trials):
    return [[event["witness"][0],(event["witness"][1]^event["witness"][2]).bit_length()-1]
            for cases in trials.values() for case in cases
            for event in case["logs"]["local"] if "witness" in event]


def journal(mode,pairs):
    prior,tag = local(parent.fetch)("relations79")
    require(tag=="7140ea1cb6f76619d123e87d97f565e2ce541ad370f2a6ef908041dc1b98e954","lineage")
    bank = Register()
    bank.store.update(prior["register"]["stream"])
    slots = sorted(bank.store)
    old = bank.get(slots)
    symbols = sorted({j*8+i for j,i in pairs})
    names = dict(zip(symbols,bank.put(symbols),strict=True))
    local(parent.seal)("refutations80",dict(parent=tag,register=bank.finish(),
                       pages=[names[j*8+i] for j,i in pairs]),mode)
    packet,_ = local(parent.fetch)("refutations80")
    restored = Register()
    restored.store = packet["register"]["stream"]
    require(restored.get(slots)==old,"old behavior")
    ids = sorted(set(packet["pages"]))
    values = dict(zip(ids,restored.get(ids),strict=True))
    require([list(divmod(values[p],8)) for p in packet["pages"]]==pairs,"journal")
    restored.check_parent()
    print("reopen",dict(restored.cost))


if __name__=="__main__":
    mode = sys.argv[1]
    data = save(mode,"traces80.json",collect())
    journal(mode,witnesses(data))
