"""Post-hoc capacity audit and binary tests for the four tied learners.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from collections import Counter
import json
from itertools import product

from books43 import HERE,require,pin,historical,halves,pick
from practice43 import Phase,RAW,build_archive,replay
from worlds43 import PRIMARY,SEED,BAGS,PREFIX,FUTURE,orders
from evaluate43 import checksum,audited,followup


def packet(name,stage):
    file = HERE/(name+"43.holo")
    require(pin(file)==(HERE/(stage+".sha256")).read_text().strip(),name)
    return json.loads(file.read_bytes())["geometry"]["coordinates"]


def tied():
    grid = packet("reader","development")["practice"]["grid"]
    programs = [tuple(p) for cost,c,p,_,_ in grid if cost==grid[0][0] and tuple(c)==RAW]
    _,books = build_archive()
    signatures = {}
    for p in programs:
        trace = []
        for book in books:
            cost,choices,clock,work = replay(book,RAW,p)
            trace.append((cost,choices,clock.events,dict(work)))
        signatures[str(p)] = checksum(trace)
    require(len(set(signatures.values()))==1,"only cost was tied")
    return programs,signatures


def questions(programs):
    """Pure diagnostic traces, not a way of observing an unknown real world."""
    waits = {p[1] for p in programs}
    require(len(waits)==1,"variable deadline")
    wait = waits.pop()
    probes = []
    for d in sorted({p[0] for p in programs}):
        for polarity,first in product((1,-1),(1,-1)):
            word = [first]+[1]*(d-2)+[-1]
            xs = [-1,1]+[0]*(wait-2*d)+word+[x*polarity for x in word]
            ys = []
            for p in programs:
                f = Phase(p)
                for x in xs:
                    y = f.feed(x)
                ys.append(y)
            probes.append((d,polarity,first,ys))
    def split(ids):
        if len(ids)==1:
            return dict(program=programs[ids[0]]),0
        choices = []
        for d,p,a,ys in probes:
            left = [j for j in ids if ys[j]<0]
            right = [j for j in ids if ys[j]>0]
            if left and right and len(left)+len(right)==len(ids):
                choices.append((max(len(left),len(right)),d,p,a,left,right))
        _,d,p,a,left,right = min(choices)
        x,i = split(left)
        y,j = split(right)
        return dict(width=d,polarity=p,first=a,negative=x,positive=y),1+max(i,j)
    tree,n = split(list(range(len(programs))))
    require(n==(len(programs)-1).bit_length(),"information bound not tight")
    return dict(tree=tree,depth=n,generated=len(probes),trits_per_probe=len(xs))


def fits(seq,program):
    width,inverse = program[2:]
    return any(all(seq[t]==(seq[t-d]^flip) for t in range(d,len(seq)))
               for d in range(1,width+1) for flip in range(1+inverse))


def compare():
    programs,signatures = tied()
    reader = packet("clocks","discovery")["archive"]
    scores = packet("transfer","transfer")["rows"]
    code,rule,*_ = historical()
    totals = {str(p):Counter() for p in programs}
    audit = Counter()
    for i in range(BAGS):
        seed = SEED+10*i
        h,r = halves(seed,PREFIX,code,rule),halves(seed+2,FUTURE,code,rule)
        # Grader only. Never give the unmirrored book to a learner.
        forms = {row[3][16:] for row in h[0][1]}
        key = ("opposed" if (3,2) in forms else "both_join" if (3,3) in forms else "clear")
        audit[key+"/bags"] += 1
        for k,sides in orders(seed):
            if k not in PRIMARY:
                continue
            for name in ("learn","reset","enabled"):
                audit[key+"/"+name] += scores[i][k][name]["verified"]
            _,book = pick(h,sides[:PREFIX])
            future = sides[PREFIX:]
            jobs,continuation = pick(r,future)
            for j,p in enumerate(programs):
                c,trial = audited(book,RAW,p)
                res = followup(trial["program"],future,jobs,continuation,code,rule)
                if j==0:
                    require(c==reader[i][k]["cost"]["learn"] and res==scores[i][k]["learn"],"drift")
                possible = int(fits(future,p))
                require(possible or not res["exact"],"capacity")
                totals[str(p)].update(prefix=c,representable=possible,**res)
    return dict(identical=signatures,questions=questions(programs),retrospective=totals,blind_spot=audit)


if __name__=="__main__":
    print(json.dumps(compare(),sort_keys=True,indent=2))
