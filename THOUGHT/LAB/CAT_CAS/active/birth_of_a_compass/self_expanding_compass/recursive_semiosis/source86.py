"""Choose codes in advance, then preserve only each encoder's bit in its stream.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run86.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, anticipate the repair cost of merging failure patterns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
import json
import sys
from source85 import HERE,history,learn,scene,source,choose,TEST,check,save
from reader86 import planner,encode


def acquire():
    fit = json.loads((HERE/"fit81.json").read_text())["full"]
    blocks,ledger = [],[]
    for b in range(64,128):
        fits,_ = learn(*history(b))
        mapping,role = fits[0]
        records = []
        streams = [[] for _ in range(8)]
        for seed in range(786004+12*b,786012+12*b):
            world,order = scene(seed)
            rows = source(world,order)
            plan = planner(rows,role)
            choices = [(t,g,first[0],plan(t,g,first[0]))
                       for t,g,_,_,first in choose(rows,fit,False) if (t,g) in TEST]
            check([q[:2] for q in choices]==TEST)
            for t,g,a,(codes,losses,worst) in choices:
                ledger.append([codes,losses,worst])
                x = order[0]
                y = world[x^(1<<a)]
                h = 2*(y[t]^world[x][t])+(y[g]^world[x][g])
                records.append([a,h])
                if h!=2:
                    for s,k in zip(streams,codes+[role,0,1,2,worst],strict=True):
                        s.append(str(encode(k,h)))
        blocks.append(dict(mapping=mapping,role=role,records=records,
                           streams=["".join(s) for s in streams]))
        if b%8==7:
            print("sealed source blocks",b-63,flush=True)
    return blocks,ledger


def main(mode):
    from run78 import local,parent,Register
    old,tag = local(parent.fetch)("memory85")
    check(tag=="5ccc04cb6f2a0aea31eded00d51be01ba7ca2b344ff7d5928617dcf16cf80ec0")
    data,ledger = acquire()
    save(mode,"predictions86.json",ledger)
    bank = Register()
    bank.store = old["register"]["stream"]
    alphabet = old["alphabet"]
    values = bank.get(alphabet)
    check(sorted(values)==list(range(16)))
    raw = json.dumps(data,sort_keys=True,separators=(",",":")).encode()
    indices = "".join(format(values.index(int(d,16)),"x") for d in raw.hex())
    bank.check_parent()
    local(parent.seal)("forget86",dict(parent=tag,register=old["register"],
                       alphabet=alphabet,indices=indices),mode)
    saved,_ = local(parent.fetch)("forget86")
    restored = Register()
    restored.store = saved["register"]["stream"]
    vals = restored.get(saved["alphabet"])
    blob = bytes.fromhex("".join(format(vals[int(i,16)],"x") for i in saved["indices"]))
    restored.check_parent()
    check(blob==raw)
    save(mode,"source86.json",json.loads(blob))
    print("memory",len(raw),dict(bank.cost),dict(restored.cost))


if __name__=="__main__":
    main(sys.argv[1])
