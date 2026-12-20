"""Seal all payloads before revealing the future goals.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, public stakes and shared budget, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run87.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, allocate a shared memory by prospective repair loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
import json
import sys
from source85 import HERE,history,learn,scene,source,choose,TEST,check,save
from risk87 import planner
from allocate87 import ARMS,stakes,schedule,pack


def collect():
    fit = json.loads((HERE/"fit81.json").read_text())["full"]
    blocks,truth = [],[]
    for b in range(128,192):
        fits,_ = learn(*history(b))
        mapping,role = fits[0]
        groups = [[] for _ in TEST]
        for j in range(8):
            w,order = scene(786004+12*b+j)
            rows = source(w,order)
            risk = planner(rows,role)
            trials = [(t,g,p[0],risk(t,g,p[0])) for t,g,_,_,p in choose(rows,fit,False)
                      if (t,g) in TEST]
            check([row[:2] for row in trials]==TEST)
            for group,(t,g,a,item) in zip(groups,trials,strict=True):
                x = order[0]
                y = w[x^(1<<a)]
                h = 2*(w[x][t]^y[t])+(w[x][g]^y[g])
                if h!=2:
                    group.append((j,a,item,h))
        contexts = []
        streams = {arm:"" for arm in ARMS}
        for (t,g),group in zip(TEST,groups,strict=True):
            contexts.append([[j,a] for j,a,_,_ in group])
            outcomes = [h for _,_,_,h in group]
            truth.append(outcomes)
            if not group:
                continue
            weights = [stakes(b,t,g)[j] for j,_,_,_ in group]
            items = [item for _,_,item,_ in group]
            for arm in ARMS:
                layout = schedule(items,weights,arm)
                size = len(group)*(2 if arm=="full" else 1)
                streams[arm]+=format(pack(layout,outcomes),f"0{size}b")
        blocks.append(dict(mapping=mapping,role=role,contexts=contexts,streams=streams))
        if b%8==7:
            print("allocated",b-127,flush=True)
    return blocks,truth

def main(mode):
    from run78 import local,parent,Register
    old,tag = local(parent.fetch)("forget86")
    check(tag=="c581ddb7021231611696261c37d2486ad38892c0bd179154fc231a914f78f52a")
    data,ledger = collect()
    save(mode,"verification87.json",ledger)
    bank = Register()
    bank.store = old["register"]["stream"]
    alphabet = old["alphabet"]
    values = bank.get(alphabet)
    check(sorted(values)==list(range(16)))
    raw = json.dumps(data,sort_keys=True,separators=(",",":")).encode()
    indices = "".join(format(values.index(int(d,16)),"x") for d in raw.hex())
    bank.check_parent()
    local(parent.seal)("budget87",dict(parent=tag,register=old["register"],
                       alphabet=alphabet,indices=indices),mode)
    saved,_ = local(parent.fetch)("budget87")
    restored = Register()
    restored.store = saved["register"]["stream"]
    vals = restored.get(saved["alphabet"])
    blob = bytes.fromhex("".join(format(vals[int(i,16)],"x") for i in saved["indices"]))
    restored.check_parent()
    check(blob==raw)
    save(mode,"source87.json",json.loads(blob))
    print("memory",len(raw),dict(bank.cost),dict(restored.cost))


if __name__=="__main__":
    main(sys.argv[1])
