"""Alternative-strategy audit from endpoint products, independent of Planner.

FRAME: readout
OFF-FRAME: unknown monotone cells and conditional local repairs
CARRIER: catalytic_tape
REPRO: python3 -B hinge_links.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving portable obstructions and executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

from hinge_check import breaches


@lru_cache(None)
def fingerprint(lo,hi):
    return tuple(breaches(lo,hi,x,y) for x,y in product(range(5),repeat=2))


def check():
    assert __debug__
    e = json.loads(Path(__file__).with_name('hinge_cases.json').read_bytes())
    tables = tuple(e['worlds'])
    logs = dict(zip(tables,e['logs']['uniform'],strict=True))
    @lru_cache(None)
    def optimal(s):
        # Integer order agrees with the endpoints on every observation box.
        if all(fingerprint(a,a) == fingerprint(s[0],s[-1]) for a in s):
            return 0,()
        ways = []
        for q in range(1,15):
            l = tuple(t for t in s if not t>>q&1)
            r = tuple(t for t in s if t>>q&1)
            if l and r:
                ways.append((1+max(optimal(l)[0],optimal(r)[0]),q))
        d = min(ways)[0]
        return d,tuple(q for v,q in ways if v==d)

    counts = Counter()
    path = {}
    def visit(s,i,prior):
        d,options = optimal(s)
        if not d:
            assert all(len(logs[t])==i for t in s)
            return set()
        q = logs[s[0]][i][0]
        assert q in options and all(logs[t][i]==[q,t>>q&1] for t in s)
        children = [tuple(t for t in s if t>>q&1==bit) for bit in range(2)]
        used = [visit(child,i+1,prior+[q]) for child in children]
        for bit,here in enumerate(children):
            if not used[bit]:
                continue
            k = logs[here[0]][i+1][0]
            absent = k not in used[1-bit]
            if not absent:
                continue
            sibling = children[1-bit]
            fixed = len({t>>k&1 for t in sibling})==1
            # An indistinguishable pair forces the same assay somewhere
            # under ANY exact strategy, even with more readings available.
            mandatory = any((a^(1<<k)) in here and
                            fingerprint(a,a)!=fingerprint(a^(1<<k),a^(1<<k)) for a in here)
            forced = optimal(here)[1]==(k,)
            new = k not in options
            flags = dict(absent=True,implied_opposite=fixed,mandatory=mandatory,
                         unique_next=forced,new_priority=new,
                         strict=fixed and mandatory and forced and new)
            for name,yes in flags.items():
                if yes:
                    counts[name] += 1
                    for a in here:
                        path.setdefault((name,a),set()).add(i)
        return {q}|used[0]|used[1]

    assert optimal(tables)[0] == 10
    visit(tables,0,[])
    for name in counts:
        longest = []
        for t in tables:
            seq = []
            for i,(x,_) in enumerate(logs[t][:-1]):
                if i not in path.get((name,t),()):
                    seq = []
                    continue
                seq = (seq or [x])+[logs[t][i+1][0]]
                if len(seq)>len(longest):
                    longest = seq
        print(name,counts[name],longest)
        if name=='absent':
            assert counts[name]==e['links']['events']['absent']
            assert len(longest)==len(e['links']['path'])
    print('independent minimax',optimal(tables),'states',optimal.cache_info().currsize)


if __name__=='__main__':
    check()
