"""Two sequential observations. All possible replies are branched before grading.

FRAME: bridge
CONSTRUCTION INPUTS: public finite machines, pulse observations, unresolved button assignments and Reader 77
VERIFICATION INPUTS: all physical assignments and both target starts, paired controls
CARRIER: catalytic_tape
REPRO: python -B run78.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an inferred relation generate the next experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic finite state machines and a reversible software register
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys
from types import FunctionType
import reader78 as r
import source77 as parent
from register69 import Register

HERE = Path(__file__).resolve().parent
GATE = HERE.parents[4]/"_research/gates/compass-semiosis/001.plan.json"
PIN = "96f4d6cdf19e157d885e88b6f3859a5b8c7ea63581a50e54893f18adc9dde6c0"
require = parent.require


def local(f):
    return FunctionType(f.__code__,dict(f.__globals__,HERE=HERE))


def machine(rng, paths):
    if not paths:
        return [[rng.randrange(7) for _ in range(3)] for _ in range(7)], [
            rng.randrange(2) for _ in range(7)]
    n = rng.randint(2,4)
    table = [[1]*3 for _ in range(n+2)]
    for j in range(n):
        table[0 if j==0 else j+1][rng.randrange(3)] = j+2
    return table,[0]*(n+1)+[1]


def lamp(env, m, s, w):
    # Independent interpreter using canonical operations.
    for operation in map(m.__getitem__,w):
        s = env[0][s][operation]
    return env[1][s]


def raw(a,b,pulse):
    maps = [m for m in r.MAPS if m.index(2)==pulse.index(1)]
    signatures = {}
    for w in r.WORDS:
        responses = tuple(lamp(a,m,0,w) for m in maps)
        if len(set(responses))==2:
            signatures = dict(zip(maps,responses))
            break
    aw = w if signatures else ()
    plans = {}
    for y in set(signatures.values()) or {None}:
        allowed = [m for m in maps if signatures.get(m)==y]
        # Reconstruct from raw events, require one polarity across all maps.
        valid = {}
        for word in r.WORDS:
            outcomes = {tuple(lamp(b,m,s,word) for s in (0,1)) for m in allowed}
            if len(outcomes)==1:
                x,z = outcomes.pop()
                if x!=z:
                    valid[word]=x
        plans[y]=valid
    return maps,aw,signatures,plans


def mask(ids):
    return sum(1<<i for i in ids)


def fit(program):
    branches = {}
    for paths,base in [(True,78000),(False,79000)]:
        for seed in range(base,base+64):
            a = machine(Random(seed),paths)
            for k in range(3):
                pulse = tuple(int(j==k) for j in range(3))
                ids = r.calibrate(pulse)
                w,x,n = r.first(a,ids,program)
                for y in ((0,1) if w else (None,)):
                    branches[seed,k,y] = mask(r.update(a,ids,w,y))
    return branches


def evaluate(seed, paths, read, program, counts):
    rng = Random(seed)
    a,b = machine(rng,paths),machine(rng,paths)
    rows = []
    for k in range(3):
        pulse = tuple(int(j==k) for j in range(3))
        maps,aw,bits,choices = raw(a,b,pulse)
        ids = r.calibrate(pulse)
        w,x,n = r.first(a,ids,program)
        require(w==aw and (not w or x==bits[maps[0]]),"first polarity")
        counts["pairs"]+=1
        counts["split_A"]+=bool(w)
        forced = len(choices)==2 and all(choices.values()) and not (
            choices[0].keys() & choices[1].keys())
        counts["forced_pairs"]+=int(forced)
        fixed = max(r.WORDS,key=lambda u:sum(u in choices[bits.get(m)] for m in maps))
        drop = r.second(b,ids,program)
        wrong = r.calibrate(pulse[1:]+pulse[:1])
        sw,_,_ = r.first(a,wrong,program)
        for m in maps:
            y = bits.get(m)
            kept = read(seed,k,y)
            require(r.MAPS.index(m) in kept and len(kept)==(1 if w else 2),"false A")
            plan = r.second(b,kept,program)
            u,z,t = plan
            valid = choices[y]
            direct = next(iter(valid),())
            require((u,z)==(direct,valid.get(direct)),"direct comparison")
            reverse = r.second(b,kept[::-1],program)
            # Remove calibration while allowing the actual A action and reply.
            blind = r.update(a,range(6),w,y)
            sham = r.update(a,wrong,sw,lamp(a,m,0,sw) if sw else None)
            arms = dict(compass=plan,raw=(direct,valid.get(direct),120),
                        erase=drop,reverse=reverse,no_cal=r.second(b,blind,program),
                        misbound=r.second(b,sham,program),
                        preset=(fixed if fixed in valid else (),valid.get(fixed),120))
            counts["search_A"]+=2*n
            counts["search_B"]+=2*t
            counts["commands"]+=2*(len(w)+len(u))
            counts["reads"]+=2*(bool(w)+bool(u))
            record = dict(seed=seed,pulse=k,map=m,A=w,bit=y,mask=mask(kept),
                          forced=forced,B=u,zero=z,arms=arms)
            rows.append(record)
            for s in (0,1):
                results = {}
                for arm,(word,zero,_) in arms.items():
                    ans = lamp(b,m,s,word)^zero if word else None
                    results[arm]=ans
                    counts[arm+("_skip" if ans is None else "_ok" if ans==s else "_wrong")]+=1
                counts["noise"]+=results["reverse"]!=results["compass"]
                require(all(v in (s,None) for key,v in results.items() if key!="misbound"),"unsafe")
    return rows


def run(mode):
    saved,h = parent.fetch("policy77")
    require(h==PIN,"parent")
    bank = Register()
    bank.store.update(saved["register"]["stream"])
    program = tuple(bank.get(saved["pages"]))
    require(list(program)==saved["fit"]["program"],"parent program")
    branches = fit(program)
    # Intern equal pages. Only addresses and reversible deltas persist.
    codes = sorted(set(branches.values()))
    pages = dict(zip(codes,bank.put(codes),strict=True))
    index = [[*k,pages[v]] for k,v in branches.items()]
    local(parent.seal)("meaning78",dict(index=index,register=bank.finish(),parent=h),mode)
    del branches,pages,codes,index,bank
    packet,_ = local(parent.fetch)("meaning78")
    bank = Register()
    bank.store = packet["register"]["stream"]
    require(tuple(bank.get(saved["pages"]))==program,"regression")
    slots = sorted(set(row[-1] for row in packet["index"]))
    restored = dict(zip(slots,bank.get(slots),strict=True))
    lookup = {(s,k,y):restored[p] for s,k,y,p in packet["index"]}
    require(len(lookup)==len(packet["index"]),"duplicate")
    bank.check_parent()
    def read(seed,k,y):
        return tuple(i for i in range(6) if lookup[seed,k,y]>>i&1)
    blank = ([[0]*3]*2,[0,0])
    require(not r.first(blank,(0,1),program)[0] and not r.second(blank,(0,),program)[0],"null")
    report = dict(plan_sha256=sha256(GATE.read_bytes()).hexdigest(),trials=["frozen78"],
                  rows={},details={},reopen=dict(bank.cost))
    costs = {"terminal reads per episode":2,"maximum command length":4,
             "words per stage":120,"calibration events":1}
    for label,base in [("paths78",78000),("tables78",79000)]:
        c = Counter()
        logs = [row for seed in range(base,base+64)
                for row in evaluate(seed,label=="paths78",read,program,c)]
        require(len(logs)==384 and c["compass_ok"]+c["compass_skip"]==768,"coverage")
        report["rows"][label]=dict(candidate=dict(value=c["compass_ok"],costs=costs),
            baseline=dict(value=c["raw_ok"],costs=costs),valid=True,uncertainty=0,
            signal=c["compass_ok"]-c["erase_ok"],noise=c["noise"])
        report["details"][label]=dict(counts=dict(c),episodes=logs)
        print(label,dict(c),flush=True)
    detail = dict(details=report.pop("details"),reopen=report.pop("reopen"))
    for filename,obj in [("episodes.json",detail),("pairs.json",report)]:
        out = HERE/filename
        data = (json.dumps(obj,sort_keys=True,separators=(",",":"))+"\n").encode()
        if mode=="record" and not out.exists():
            with out.open("xb") as f:
                f.write(data)
        require(out.read_bytes()==data,"replay drift")


if __name__=="__main__":
    run(sys.argv[1])
