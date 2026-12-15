"""Invent a trust floor on artificial signs before accepting any new reading.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from random import Random
from pathlib import Path
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from family52 import check,certify,encode,decode


def select(votes):
    """Require both arms and distinct histories, adapted from OpenCode Go Flash."""
    table = defaultdict(list)
    for i,a,s,f,x in votes:
        check(type(i) is int and a in (16,17) and x in (1,-1) and 0<=s<=4 and 0<=f<1024)
        table[s,f].append((i,a,x*(2*a-33)))
    chosen = []
    stats = []
    for (s,f),rows in sorted(table.items()):
        sign = Counter(r for i,a,r in rows)
        cnt = [sum(b==a for i,b,r in rows) for a in (16,17)]
        ids = [len({i for i,b,r in rows if a==b}) for a in (16,17)]
        if len(sign)==1 and min(cnt)>=50 and min(ids)>=8:
            chosen.append((-len(rows),s,f,rows[0][-1]))
        stats.append([s,f,sign[-1],sign[1],cnt,ids])
    return [(s,f,r) for n,s,f,r in sorted(chosen)[:6]],stats


def counterfeit(seq,rng):
    return [[t,a,s,f,rng.choice((-1,1)) if x else 0] for t,a,s,f,x in seq]


def matched(seq,rng):
    """Exchange whole receipts among addresses purchased with the same arm."""
    pools = {a:[r[2:] for r in seq if r[1]==a] for a in (16,17)}
    for group in pools.values():
        rng.shuffle(group)
    return [[t,a,*pools[a].pop()] for t,a,s,f,x in seq]


def fit(seqs,high):
    work = Counter()
    rng = Random(52030005)
    null = []
    for rep in range(4):
        top = 0
        for seq in seqs:
            fake = counterfeit(seq,rng)
            # Conditional on the dates and erasures. A stress test, not a p-value.
            top = max(top,certify(fake,high,work,score=True))
            work["null"] += len(fake)+1
        null.append(top)
    gate = 1+max(null)
    votes,original,local = [],[],[]
    paired = []
    contributing = admitted = 0
    for i,seq in enumerate(seqs):
        labels = certify(seq,high,work)
        if not labels:
            continue
        contributing += 1
        score = certify(seq,high,work,score=True)
        current = [(i,a,s,f,labels[t]) for t,a,s,f,x in seq if not x and t in labels]
        check(len(current)==len(labels))
        work["gather"] += len(seq)+len(current)
        votes.extend(current)
        if score>=gate:
            original.extend(current)
            contrast = max(certify(matched(seq,rng),high,work,score=True) for _ in range(8))
            work["matched"] += 8*(4*len(seq)+1)
            paired.append([i,score,contrast])
            if score>contrast:
                local.extend(current)
                admitted += 1
    # One teacher can poison the shared instruction. Compare every contributor
    # to the most convincing counterfeit across the entire selected pool.
    joint = 1+max([gate-1]+[r[2] for r in paired])
    reliable = {i for i,score,_ in paired if score>=joint}
    qualified = [row for row in original if row[0] in reliable]
    work["pool"] += 2*len(paired)+len(original)
    rules,passed = select(qualified)
    individual,locally = select(local)
    first,initial = select(original)
    raw,all_rows = select(votes)
    scramble = [list(row) for row in qualified]
    signs = [r[4] for r in scramble]
    rng.shuffle(signs)
    for row,x in zip(scramble,signs,strict=True):
        row[4] = x
    placebo,_ = select(scramble)
    work["induce"] += 12*(len(qualified)*2+len(votes)+len(original)+len(local))+3*len(signs)
    instruction = encode(rules)
    check(tuple(rules)==decode(instruction))
    return dict(program=instruction,rules=rules,without_gate=raw,placebo=placebo,null=null,
                unmatched=first,initial=initial,paired=paired,
                local=individual,local_rows=locally,local_teachers=admitted,joint=joint,
                gate=gate,contributing=contributing,admitted=len(reliable),ungated=len(votes),
                admitted_labels=len(qualified),all_rows=all_rows,passed=passed,work=work)


if __name__=="__main__":
    print(json.dumps(fit(*json.load(sys.stdin))))
