"""Fit a two-choice policy from practice outcomes. No simulator imports.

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
from itertools import product
import json
import sys

# New losses per sample, preference for a table or socket edit on
# ties, backup diversity, preference for independent wiring.
PROGRAMS = list(product((0,1,4,16),(-1,0,1,2),(-1,1),(0,1,2)))
RIVALS = ("learned","count","saved","preserve","frozen","scratch","table","ordinary",
          "erased","diverse")


def route(op):
    if op=="ordinary":
        return "swap"
    if op=="erased":
        return "blind"
    return "learned"


def choose(rows,prog,op):
    price,prior,direction,backup = PROGRAMS[prog]
    if op in ("count","saved","preserve","frozen","scratch","table"):
        price,prior,direction,backup = (0 if op=="saved" else 1),0,1,0
    if op=="diverse":
        backup = 2
    def allowed(t,c):
        if op=="preserve":return t==0
        if op=="table":return c==0
        if op=="scratch":return c>=2
        return True
    def key(i):
        t,c,h,b,s = rows[i]
        missed = h.bit_count()+price*(b|s).bit_count()
        if op=="frozen":
            return (t,missed,c,0)
        return (missed,prior*t,direction*(t+c),0)
    options = [i for i,(t,c,*_) in enumerate(rows) if allowed(t,c)]
    if len(options)<=1:
        return options
    a = min(options,key=key)
    options.remove(a)
    t,c,h,b,s = rows[a]
    def second(i):
        u,w,x,y,z = rows[i]
        change = (t,c>0)!=(u,w>0)
        shared = ((h|b|s)&(x|y|z)).bit_count()
        return (key(i)[0],shared if backup else 0,
                int(backup==2 and not change),*key(i)[1:])
    return [a,min(options,key=second)]


def fit(experience):
    def score(i):
        wins = fast = edits = 0
        for rows,labels in experience:
            for j,a in enumerate(choose(rows,i,"learned")):
                if labels[a]:
                    wins += 1
                    fast += int(j==0)
                    edits += sum(rows[a][:2])
                    break
        return [-wins,-fast,edits,i]
    ranking = sorted(score(i) for i in range(len(PROGRAMS)))
    return dict(policy=ranking[0][-1],program=list(PROGRAMS[ranking[0][-1]]),
                rank=ranking[:5],n=len(experience),size=len(ranking),
                ties=sum(r[:3]==ranking[0][:3] for r in ranking))


def predict(batch,index):
    return [{op:choose(pool[route(op)],index,op) for op in RIVALS} for pool in batch]


if __name__=="__main__":
    job,data = json.load(sys.stdin)
    print(json.dumps(fit(data) if job=="fit" else predict(data,job),separators=(",",":")))
