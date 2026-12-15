"""Counterexamples to the buying policy supply its next exercise.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from random import Random
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from adversary48 import worst
from sensor48 import study
from buyer48 import check,opening,play,WINDOW,TAILS,encode,decode
from worlds46 import gardens


def compile_opening():
    """Search for a short GF(2) circuit by separating its least seen clocks."""
    lengths = (191,128,96)
    work = Counter()
    memo = {}
    def objective(masks):
        if masks in memo:
            return memo[masks]
        offers = [(t,opening(t,masks)) for t in range(max(lengths))]
        answers = [worst(offers[:n]) for n in lengths]
        work["products"] += len(offers)*len(masks)
        work["offer_checks"] += sum(lengths)*112
        work["slots"] += len(lengths)*2*sum(range(1,57))
        work["circuits"] += 1
        score = sum(r[0] for r in answers)
        memo[masks] = (score,[r[0] for r in answers],answers)
        return memo[masks]
    path = []
    code = (1,)
    while True:
        v,counts,rivals = objective(code)
        path.append(dict(code=code,score=v,contacts=counts,rivals=rivals))
        if len(code)==6:
            break
        # An edit can arise only from an actual missed sign of a least seen world.
        edits = set()
        for n,(_,d,p,word) in zip(lengths,rivals,strict=True):
            for i in range(n):
                if 2*opening(i,code)-33==word[i%d]*p**(i//d):
                    continue
                work["misses"] += 1
                for a in range(8):
                    for b in range(a,8):
                        mask = (1<<a)|(1<<b)
                        if i&mask==mask and mask not in code:
                            edits.add(tuple(sorted((*code,mask))))
                        work["edits"] += 1
        if not edits:
            break
        best = max(sorted(edits),key=lambda row:objective(row)[:2])
        if objective(best)[:2]<=objective(code)[:2]:
            break
        code = best
    return path,work


def school(logs,memory,path,rates):
    work = Counter()
    rng = Random(480127)
    kernels = [(w,1) for _,w,_ in gardens(logs,memory,work)]
    kernels += [(word,p) for step in path for n,d,p,word in step["rivals"]]
    check(len(kernels)>0)
    samples = []
    for j,(word,p) in enumerate(kernels):
        d = len(word)
        shift = rng.randrange(d) if j<16 else 0
        size = WINDOW+128
        table = [word[(t+shift)%d]*p**((t+shift)//d) for t in range(size)]
        # Each tick has one sampled opportunity. A response can be elicited
        # with either orientation according to the learned empirical rates.
        val = [rng.random() for _ in range(WINDOW)]
        for phase in ("stable","drift","shock"):
            stream = table.copy()
            if phase=="drift":
                split = rng.randint(1,WINDOW//2)
                stream[:split] = rng.choices((-1,1),k=split)
            if phase=="shock":
                split = WINDOW-rng.randint(8,100)
                stream[split:] = rng.choices((-1,1),k=size-split)
            samples.append((phase,stream,val))
            work["world_ticks"] += size
    return samples,work


def practice(samples,terms,rates,program):
    c = Counter()
    for phase,stream,val in samples:
        def read(t,a):
            y = stream[t]
            hits,total = rates[int(2*a-33==y)]
            return y if val[t]*total<hits else 0
        pred,stats = play(program,terms,read)
        c.update(queries=stats["used"],work=sum(stats["work"].values()))
        if pred:
            p,word = pred
            ok = all(word[k%len(word)]*p**(k//len(word))==stream[WINDOW-1+k]
                     for k in range(1,129))
            tag = "right" if ok else "wrong"
        else:
            tag = "skip"
        c[phase+"_"+tag] += 1
        c[tag] += 1
    return dict(program=program,stats=c,score=c["right"]-4*c["wrong"])


def train(trails,memory,terms,ranking):
    evidence = study(trails,memory,ranking)
    path,meter = compile_opening()
    logs = [[x for a,s,f,x in rows] for rows in trails]
    samples,work = school(logs,memory,path,evidence["rates"])
    meter.update(work)
    # The generator adversarially repairs alternation even if the historical
    # data contain no traces of its most difficult inputs.
    masks = tuple(path[-1]["code"])
    check(path[0]["score"]==0 and path[-1]["score"]>0)
    tested = {}
    agenda = {(1,0,64)}
    stages = []
    while agenda:
        more = set()
        for threshold,delay,tail in sorted(agenda):
            code = (threshold,delay,tail,masks)
            trial = practice(samples,terms,evidence["rates"],code)
            c = trial["stats"]
            tested[code[:3]] = trial
            meter.update(queries=c["queries"],policy_work=c["work"])
            if c["drift_skip"] or c["drift_wrong"]:
                more.update((threshold,s,tail) for s in range(4))
            if c["stable_skip"] or c["drift_skip"]:
                more.update((q,delay,tail) for q in (1,2,4,8))
                more.update((threshold,delay,v) for v in TAILS)
        stages.append(sorted(agenda))
        agenda = more-tested.keys()
    def rank(v):
        s = v["stats"]
        return -v["score"],s["wrong"],s["queries"],s["work"],v["program"]
    trials = sorted(tested.values(),key=rank)
    best = trials[0]["program"]
    message = encode(evidence["atoms"],best)
    check(decode(message)[0]==evidence["atoms"])
    return dict(sensor=evidence,path=path,lessons=len(samples),meter=meter,
                edits=stages,trials=trials,winner=best,message=message)


if __name__=="__main__":
    print(json.dumps(train(*json.load(sys.stdin))))
