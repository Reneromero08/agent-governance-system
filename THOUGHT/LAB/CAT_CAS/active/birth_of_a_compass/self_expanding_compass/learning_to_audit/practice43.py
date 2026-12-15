"""Fit a filter from aligned practice logs, then fit the cost of gathering clock evidence.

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
from itertools import product
from random import Random
from books43 import historical, halves, pick, require, b
from clean43 import fit, clean, vote
from phase43 import Phase

TRAIN = 4310300
RESET = (2,0,56,1)
SIMPLE = (6,16,56,1)
RAW = (0,0,0)


def streams(seed,n):
    r = Random(seed+1)
    a,b0 = r.sample(range(7,17),2)
    start = r.randrange(2)
    yield [start ^ (t//a%2) for t in range(n)]
    yield [start ^ int(t%(a+b0)>=a) for t in range(n)]
    seq = []
    while len(seq)<n:
        seq.extend([1-seq[-1] if seq else start]*(a+r.randint(-2,2)))
    yield seq[:n]
    yield [r.randrange(2) for _ in range(n)]


def replay(book,filter_code,instruction):
    """Give the learner a causal stream, excluding both unselected entries."""
    gen = Phase(instruction) if instruction else None
    a = 17
    total = flips = last = 0
    choices = []
    for i,(_,_,costs,sites) in enumerate(book):
        price,site = costs[a],sites[a]
        total += price
        choices.append((a,site,price))
        if i==len(book)-1:
            break
        x = clean(filter_code,a,site,price)
        last = x or last
        pred = gen.feed(x) if gen else last
        nxt = a if not pred else 16+int(pred>0)
        flips += int(a!=nxt)
        a = nxt
    work = Counter(gen.work) if gen else Counter(feed=len(book)-1)
    # One additional lookup for the nontrivial learned filter.
    if filter_code[1]:
        work["filter"] += len(book)-1
    require(work["feed"]==len(book)-1,"clock")
    return total+flips+sum(work.values()),choices,gen,work


def build_archive():
    code,rule,*_ = historical()
    rows,books = [],[]
    for i in range(6):
        seed = TRAIN+10*i
        base = halves(seed,384,code,rule)
        for j,sides in enumerate(streams(seed,384)):
            _,book = pick(base,sides)
            books.append(book)
            for t,(_,_,fees,sites) in enumerate(book):
                for a in (16,17):
                    rows.append((i,j,t,a,sites[a],fees[a]))
    return rows,books


def bank(rows):
    """A second induction bias. Refuse every historically conflicting class."""
    pending = {}
    bad = set()
    for i,j,t,a,s,f in rows:
        k = (i,j,t)
        if k not in pending:
            pending[k] = (a,s,f)
        else:
            aa,ss,ff = pending.pop(k)
            if vote(a,s)*vote(aa,ss)<0:
                bad.update(((s,f),(ss,ff)))
    if not bad:
        return []
    # Restrict learning to a single representable equality or interval.
    possible = {(s,op,f) for s,f in bad if f<256 for op in (1,2,3)}
    applicable = [p for p in possible if all(clean(p,16,s,f)==0 for s,f in bad)]
    if not applicable:
        return []
    return [min(applicable,key=lambda p:(sum(not clean(p,a,s,f) and bool(vote(a,s))
                     for i,j,t,a,s,f in rows),p))]


def train():
    rows,books = build_archive()
    empirical,stats = fit(rows)
    only_one = fit(rows[::2])[0]
    require(only_one==RAW and fit(list(reversed(rows)))[0]==empirical,"matching")
    options = sorted(set([RAW,empirical]+bank(rows)))
    schedules = list(product((2,4,6,8,12,16),(0,16,48,96),(56,),(0,1)))
    ledger = []
    for censor,inst in product(options,schedules):
        counts = Counter()
        for book in books:
            total,_,g,work = replay(book,censor,inst)
            counts.update(cost=total,writes=sum(e[1]=="write" for e in g.events),
                          controller=sum(work.values()))
        ledger.append((counts["cost"],censor,inst,counts["controller"],counts["writes"]))
    ledger.sort()
    _,censor,inst,_,_ = ledger[0]
    fixed = {str(c):sum(replay(book,c,None)[0] for book in books) for c in options}
    return censor+inst,dict(archive_jobs=len(rows)//2,paired_solver=sum(row[-1] for row in rows),
             classifiers=options,empirical=empirical,stats=stats,grid=ledger,no_clock=fixed,
             controller_training=sum(r[3] for r in ledger),one_reader=only_one)


if __name__=="__main__":
    p,log = train()
    print(p,log["stats"],log["classifiers"],log["no_clock"],log["grid"][:4])
