"""Check every menu by decoding each branch directly on all four abstract continuations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import Counter
from itertools import combinations

from plan_replies import check,dictionary


def independent():
    # A balanced first cut pure in the answer attains the maximal
    # split count (16) on eight rows. Every successful two-reading
    # tree needs such a cut. Two distinct pure balanced cuts already
    # separate the four labels, so changing order cannot matter.
    details = []
    cuts = list(range(2,256,2))
    for code in range(4):
        classes = [(i,4+(i^code)) for i in range(4)]
        valid = {}
        for first in cuts:
            if first.bit_count()!=4 or any((first>>i^first>>j)&1 for i,j in classes):
                continue
            cells = [[(i,j) for i,j in classes if first>>i&1==bit] for bit in (0,1)]
            def wins(second,pairs):
                (a,b),(c,d) = pairs
                return not ((second>>a^second>>b)&1 or (second>>c^second>>d)&1) and (
                            (second>>a^second>>c)&1)
            valid[first] = {q:sum(int(wins(q,pairs))<<bit for bit,pairs in enumerate(cells))
                            for q in cuts}
        check(len(valid)==3,"Balanced partitions")
        details.append(valid)
    counts = Counter()
    for a,b,c in combinations(cuts,3):
        vote = []
        for eligible in details:
            hit = (a in eligible)+(b in eligible)+(c in eligible)
            if hit>=2:
                vote.append(3)
            elif not hit:
                vote.append(0)
            else:
                h = eligible.get(a) or eligible.get(b) or eligible[c]
                vote.append(2 if h[a]|h[b]|h[c]==3 else 0)
        counts[tuple(vote)] += 6
    data = dictionary()
    expected = {e["prediction"]:e["count"] for e in data["entries"]}
    expected[(0,0,0,0)] = data["silent"]
    check(dict(counts)==expected and all(p.count(2)<=2 and p.count(3)<=3 and
          not (2 in p and 3 in p) and 1 not in p for p in counts),"Census or capacity failed")
    return dict(profiles=len(counts),ordered=sum(counts.values()),silent=counts[(0,0,0,0)])


if __name__=="__main__":
    print(independent())
