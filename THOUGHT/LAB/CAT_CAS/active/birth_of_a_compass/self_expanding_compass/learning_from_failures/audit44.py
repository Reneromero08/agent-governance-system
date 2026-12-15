"""After grading, measure lost and misleading votes. Never loaded by synthesis.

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
from itertools import combinations
from evidence44 import historical, halves, pick, PREFIX, PRIMARY, masked_replay, checksum, require
from induct44 import decode, data, transform
from trial44 import cohorts
from run44 import fetch
from scale44 import extend, observations


def retrospective(histogram, alphabet):
    """The grader gets the labels, unlike induction. Try every rule this short."""
    frontier = []
    count = 0
    for length in range(3):
        for atoms in combinations(alphabet, length):
            if len({v%4096 for v in atoms}) != length:
                continue
            count += 1
            kept = wrong = 0
            for (row, target), n in histogram.items():
                y = transform(row, atoms)
                if y:
                    kept += n
                    wrong += n*(y != target)
            if wrong == 0:
                frontier.append((kept, atoms))
    return count, sorted(frontier, reverse=True)


def inspect():
    old = (16,96,56,1)
    search, _ = fetch("search44")
    answers, _ = fetch("answers44")
    outcome, _ = fetch("results44")
    program, _ = decode(search["fit"]["code"], old)
    require(program == (4,1027,2085), "proof for a different rule")
    code, rule, *_ = historical()
    totals = defaultdict(Counter)
    histograms = defaultdict(Counter)
    examples = {}
    for cohort, group in cohorts():
        result = outcome["results"][cohort]
        rows = answers["archive"][cohort]
        for (i,seed), archived in zip(group,rows,strict=True):
            category = cohort if i in result["blind"] else "other"
            base = halves(seed, PREFIX, code, rule)
            for name,sides,d,start in extend(seed, PREFIX+128):
                if name not in PRIMARY:
                    continue
                _, book = pick(base,sides[:PREFIX])
                _, trail, _ = masked_replay(book,old)
                row = archived[name]
                require(row["trace"] == checksum(trail), "unmatched audit trail")
                stream = data(trail[:-1])
                report = observations(stream,program[1:],sides,d,start)
                report.update(trials=1, observations=len(stream))
                for t,((x,keys),(_,site,fee)) in enumerate(zip(stream,trail[:-1],strict=True)):
                    if x:
                        histograms[cohort][((x,keys), 2*sides[t]-1)] += 1
                    kept = transform((x,keys),program[1:])
                    require(kept == (0 if site==3 or fee==37 else x), "predicate drift")
                    if x and x!=2*sides[t]-1:
                        report["wrong_site"+str(site)] += 1
                        report["wrong_bill"+str(fee)] += 1
                        examples.setdefault((site,fee),(cohort,i,name,t))
                totals[category].update(report)
                if cohort == "fresh":
                    totals["all_fresh"].update(report)
    rules = {k:retrospective(v,search["fit"]["alphabet"]) for k,v in histograms.items()}
    return dict(totals),examples,rules


if __name__=="__main__":
    stats,examples,rules = inspect()
    for name, totals in stats.items():
        print(name,dict(totals),flush=True)
    print("first examples",examples)
    print("all zero-error rules of length at most two", rules)
