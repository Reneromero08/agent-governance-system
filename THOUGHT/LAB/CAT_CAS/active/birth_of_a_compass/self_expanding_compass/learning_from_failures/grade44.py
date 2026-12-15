"""Cold verification. Aggregate by base bag. Separate success, noise and cost.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
from collections import Counter, defaultdict
from random import Random

from evidence44 import (require, historical, halves, pick, orders, NAMES, PREFIX,
                        PRIMARY, FUTURE)
from books43 import b, join
from evaluate43 import followup
from trial44 import cohorts, complete


def paired(rows, key, ref):
    """Adapted from OpenCode Go Flash. Each draw takes the entire bag."""
    if not rows:
        raise ValueError("empty sample")
    diffs = []
    gains = losses = 0
    for row in rows:
        a, baseline = row[key], row[ref]
        if not all(type(v) is int and 0 <= v <= 3 for v in (a, baseline)):
            raise ValueError("expected bag counts")
        diffs.append(a-baseline)
        gains += baseline == 0 and a > 0
        losses += a == 0 and baseline > 0
    rng = Random(441101)
    n = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(2000))
    return dict(delta=sum(diffs), lo=boots[49], hi=boots[1949], gains=gains, losses=losses)


def expand(table, n=128):
    """Flash validation with corrected origin. Slot zero is deliberately skipped."""
    if not isinstance(table,list) or len(table) != 2:
        raise ValueError("table")
    p, cycle = table
    if type(p) is not int or p not in (1,-1):
        raise ValueError("polarity")
    if not isinstance(cycle, list) or not 1 <= len(cycle) <= 56:
        raise ValueError("width")
    if any(type(x) is not int or x not in (-1,0,1) for x in cycle):
        raise ValueError("sign")
    if type(n) is not int or n < 0:
        raise ValueError("length")
    d = len(cycle)
    return [cycle[i%d] * p**(i//d) for i in range(1,n+1)]


def checked(table, sides, jobs, book, code, rule):
    grade = followup(table, sides, jobs, book, code, rule)
    if complete(table):
        signs = expand(table)
        exact = all(s == 2*x-1 for s,x in zip(signs,sides,strict=True))
        cost = b.bill(book, [16+int(s>0) for s in signs])+1
    else:
        exact, cost = False, join(book)
    require((grade["exact"],grade["cost"],grade["verified"]) ==
            (int(exact),cost,int(exact and cost<join(book))), "independent grader")
    return grade


def evaluate(archive, cohort, group):
    code, rule, *_ = historical()
    sums = defaultdict(Counter)
    records, missed, solved, new_streams = [], [], [], []
    for (i,seed), bag in zip(group, archive, strict=True):
        follow = halves(seed+2, FUTURE, code, rule)
        scores = Counter()
        for schedule, signals in orders(seed):
            suffix = signals[PREFIX:]
            jobs, book = pick(follow, suffix)
            row = bag[schedule]
            answers, cache = {}, {}
            for name, (table, fee, any_write) in row["terms"].items():
                key = None if not table else (table[0], tuple(table[1]))
                if key not in cache:
                    cache[key] = checked(table, suffix, jobs, book, code, rule)
                result = cache[key]
                answers[name] = result["verified"]
                scopes = [schedule]+(["primary"] if schedule in PRIMARY else [])
                for scope in scopes:
                    c = sums[scope+"/"+name]
                    c.update(result)
                    c.update(prefix=fee, total=fee+result["cost"], trials=1, installs=any_write)
                    if name=="child":
                        c.update(eligible=int(row["audit"]["eligible"]),
                                 draft_streams=int(row["audit"]["draft_cells"] > 0),
                                 extra=row["audit"]["bill"])
            require(answers["cut"] == answers["learn"] <= answers["child"], "retention")
            require(row["terms"]["cut"][1] == row["terms"]["child"][1], "cut price")
            if schedule in PRIMARY:
                scores.update(answers)
                if answers["child"] and not any(answers[k] for k in NAMES):
                    new_streams.append([i, schedule])
        if not any(scores[n] for n in NAMES):
            missed.append(i)
            if scores["child"]:
                solved.append(i)
        records.append(dict(scores))
    if cohort == "development":
        require(len(missed) == len(group), "original failures did not reproduce")
    totals = {n:dict(**sums["primary/"+n], bags=sum(r[n]>0 for r in records),
                     fair_installs=sums["fair/"+n]["installs"],
                     fair_complete=sums["fair/"+n]["complete"]) for n in records[0]}
    comparisons = {n:paired(records,"child",n) for n in records[0] if n!="child"}
    passed = bool(solved and comparisons["cut"]["lo"]>0 and
                  totals["child"]["fair_installs"]*10 <= len(group))
    print(cohort, "blind",len(missed),"reached",solved,"paired",comparisons["cut"],flush=True)
    for n, t in totals.items():
        print(n, {k:t[k] for k in ("verified","bags","fair_installs","total")},flush=True)
    return dict(totals=totals, blind=missed, reached=solved, new=new_streams, rows=records,
                paired=comparisons, sums=sums, passed=passed)


def score(archive):
    return {c:evaluate(archive[c],c,g) for c,g in cohorts()}
