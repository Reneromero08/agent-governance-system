"""Acquire source interventions without specifying destination tasks.

FRAME: bridge
CONSTRUCTION INPUTS: visible source rows, source action and feedback, then fresh state and changed goal, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run84.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer one failed intervention across states and roles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
import json
import sys
from run82 import HERE, scene, check, save
from reader83 import choose

BANKS = {"near84":784000, "far84":785000}


def source(world, order):
    return [(z,world[z]) for z in order if (z^order[0]).bit_count()!=1][:6]


def acquire(fit):
    out = []
    for start in BANKS.values():
        for seed in range(start,start+256):
            w, order = scene(seed)
            x = order[0]
            decisions = list(choose(source(w,order),fit,False))
            for t,g,_,_,first in decisions:
                a = first[0]
                y = w[x^(1<<a)]
                h = 2*(w[x][t]^y[t])+(w[x][g]^y[g])
                out.append([a,h])
    return out


def seal(mode):
    from run78 import local, parent, Register
    packet, tag = local(parent.fetch)("control81")
    check(tag=="1a7b519112ce7a2b857e5ecf3ce2c10953a0a84739edfa8987d9b36c77474adc")
    register = Register()
    register.store = packet["register"]["stream"]
    ids = sorted(set(packet["pages"]))
    values = dict(zip(ids,register.get(ids),strict=True))
    raw = bytes.fromhex("".join(format(values[i],"x") for i in packet["pages"]))
    check(raw+b"\n"==(HERE/"fit81.json").read_bytes())
    records = acquire(json.loads(raw)["full"])
    # Reuse inherited symbols. Store page indices, not duplicate weight pages.
    digits = "".join(format(ids.index(next(k for k in ids if values[k]==v)),"x")
                     for row in records for v in row)
    local(parent.seal)("transfer84",dict(parent=tag,register=packet["register"],
                       alphabet=ids,indices=digits),mode)
    register.check_parent()
    saved, _ = local(parent.fetch)("transfer84")
    bank = Register()
    bank.store = saved["register"]["stream"]
    symbols = bank.get(saved["alphabet"])
    stream = [symbols[int(d,16)] for d in saved["indices"]]
    decoded = [stream[i:i+2] for i in range(0,len(stream),2)]
    bank.check_parent()
    check(records==decoded)
    save(mode,"source84.json",decoded)
    print(len(records),dict(register.cost),dict(bank.cost))


if __name__=="__main__":
    seal(sys.argv[1])
