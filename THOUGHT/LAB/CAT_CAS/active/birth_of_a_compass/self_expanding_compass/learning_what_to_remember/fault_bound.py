"""Independent lower check with fixed literal words. Even repeated questions are allowed here.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_fault.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, identify the information cost of a corrupted observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one erroneous answer per run, fixed anonymous device, no repeated questions
"""
from functools import cache
from itertools import combinations
from evidence import check


def literal(n):
    rows = {}
    names = set(range(n))
    probes = [set(q) for k in range(1,n) for q in combinations(sorted(names),k)]
    for k in range(1,n+1):
        for members in combinations(sorted(names),k):
            s = set(members)
            for word in [tuple(int(bool(s&q)) for q in probes),
                         tuple(int(s<=q) for q in probes)]:
                check(rows.setdefault(word,members)==members,'Full records not unique')
    return probes,rows


def distance(n):
    probes,rows = literal(n)
    def pairs():
        for x,y in combinations(rows,2):
            a,b = rows[x],rows[y]
            if a!=b and min(len(a),len(b))<=2:
                diff = [sorted(q) for q,u,v in zip(probes,x,y,strict=True) if u!=v]
                yield len(diff),[a,b,diff]
    d,example = min(pairs())
    return dict(size=n,probes=len(probes),words=len(rows),distance=d,witness=example)


def fixed(n):
    # Each pair of incompatible targets needs three differing bits.
    # At distance four, at most one of the four may be dropped.
    qs,rows = literal(n)
    separation = {sum(1<<i for i,(u,v) in enumerate(zip(x,y,strict=True)) if u!=v)
                  for x,y in combinations(rows,2)
                  if rows[x]!=rows[y] and min(len(rows[x]),len(rows[y]))<=2}
    check(min(m.bit_count() for m in separation)==4,'Unexpected geometry')
    exclude = [0]*len(qs)
    for m in separation:
        if m.bit_count()==4:
            for i in range(len(qs)):
                if m>>i&1:
                    exclude[i] |= m
    best,visits = 0,0
    def extend(omit,remaining):
        nonlocal best,visits
        visits += 1
        if omit.bit_count()>best.bit_count():
            if any((m&~omit).bit_count()<3 for m in separation):
                return
            best = omit
        while omit.bit_count()+remaining.bit_count()>best.bit_count():
            bit = remaining&-remaining
            remaining ^= bit
            extend(omit|bit,remaining&~exclude[bit.bit_length()-1])
    extend(0,(1<<len(qs))-1)
    return dict(calls=visits,constraints=len(separation),
                positions=[j for j in range(len(qs)) if not best>>j&1])


def independent(n,limit):
    # A lower bound using only required small outcomes, plus
    # the single fact that at least one other leaf is needed
    # if any large outcome is still present. No query exclusion.
    tests,labels = literal(n)
    wanted = frozenset(i for i,w in enumerate(labels) if len(labels[w])<=2)
    predictions = [frozenset(i for i,w in enumerate(labels) if w[j])
                   for j in range(len(tests))]
    check(len(wanted)==n*n,'Singleton quotient')
    calls = [0,0]
    def enough(fresh,used,t):
        slots = (t+1)*len(fresh&wanted)+len(used&wanted)
        return slots+int(not (fresh<=wanted and used<=wanted))<=2**t

    @cache
    def wins(fresh,used,remaining):
        calls[0] += 1
        active = fresh|used
        if not (active&wanted) or len(active)==1:
            return True
        if remaining==0 or not enough(fresh,used,remaining):
            return False
        distinct = set()
        children = []
        for col in predictions:
            yes = active&col
            no = active-col
            if not yes or not no or yes in distinct or no in distinct:
                continue
            distinct.add(yes)
            calls[1] += 1
            # If a word differs from the received bit, it
            # survives only when no previous bit was wrong.
            halves = [(fresh&same,(used&same)|(fresh&other)) for same,other in
                      ((no,yes),(yes,no))]
            if all(enough(x,y,remaining-1) for x,y in halves):
                halves.sort(key=lambda z:(len(z[0])*remaining+len(z[1])),reverse=True)
                children.append(halves)
        return any(all(wins(x,y,remaining-1) for x,y in halves) for halves in children)

    result = wins(frozenset(range(len(labels))),frozenset(),limit)
    log = dict(possible=result,states=calls[0],columns=calls[1],hits=wins.cache_info().hits)
    wins.cache_clear()
    return log
