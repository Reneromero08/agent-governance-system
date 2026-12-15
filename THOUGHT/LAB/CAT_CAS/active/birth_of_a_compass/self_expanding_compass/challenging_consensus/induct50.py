"""Learn a repeat requirement from broken histories and their counterfeits.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import json
import sys
from pathlib import Path
from collections import Counter
from random import Random

sys.path.insert(0,str(Path(__file__).resolve().parent))
from distances50 import check,propose,supported,Spacings


def null_max(events,lower,upper,work):
    scan = Spacings(lower,upper)
    highest = 0
    prefix = []
    for t,x in events:
        prefix.append((t,x))
        scan.add(t,x,work)
        # One observation contributes at most one edge per candidate lag.
        if scan.emerge(prefix,highest+1,work):
            highest += 1
    return highest


def fit(records,lower,upper):
    work = Counter()
    check(all(all(x in (-1,0,1) for t,x in r) for r in records))
    broken = []
    top = Counter()
    winners = []
    for log in records:
        series = [(t,x) for t,x in log if x]
        work["project"] += len(log)
        if supported(series,lower,work):
            continue
        broken.append(series)
        choices = propose(series,lower,upper,work)
        work["reduce"] += len(choices)
        if choices:
            winner = max(choices)
            winners.append(winner)
            top[-winner[1],winner[2]] += 1
    check(len(broken)>0 and len(top)>1)
    (champion,p),mass = top.most_common(1)[0]
    check(mass>top.most_common(2)[1][1])
    rng = Random(5099)
    rounds = []
    for _ in range(4):
        maximum = 0
        noise = Counter()
        for series in broken:
            ys = [x for t,x in series]
            rng.shuffle(ys)
            fake = [(t,x) for (t,y),x in zip(series,ys,strict=True)]
            work["shuffle"] += 2*len(ys)
            maximum = max(maximum,null_max(fake,lower,upper,work))
            choices = propose(fake,lower,upper,work)
            work["reduce"] += len(choices)
            if choices:
                _,minus_d,sign = max(choices)
                noise[-minus_d,sign] += 1
        rounds.append([maximum,noise.most_common(1)[0][1]])
    level = 1+max(k for k,_ in rounds)
    check(mass>max(k for _,k in rounds) and level<256)
    # The leading recurrence is saved for a fixed-expansion control. The
    # generative reader uses only the repeat threshold at deployment.
    return dict(message=[level,champion//256,champion%256,int(p>0)],
                examples=len(records),contradictions=len(broken),nominations=len(winners),
                top=[[d,p,k] for (d,p),k in top.most_common(10)],nulls=rounds,work=work)


if __name__=="__main__":
    print(json.dumps(fit(*json.load(sys.stdin))))
