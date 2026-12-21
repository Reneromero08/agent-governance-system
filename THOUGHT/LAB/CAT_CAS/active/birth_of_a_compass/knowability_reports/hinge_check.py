"""Independent finite checks of Hinge's induction and adaptive decisions.

FRAME: readout
OFF-FRAME: unknown monotone cells and conditional local repairs
CARRIER: catalytic_tape
REPRO: python3 -B hinge_check.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving portable obstructions and executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

from clasp_check import adaptive,oracle


@lru_cache(None)
def breaches(lo,hi,p,q):
    # Product state records which child programs have missed a label.
    # Use the actual wire patterns, including all possibilities, no recipes.
    states = {0}
    for op,bit,times in ((lo,1,p),(hi,0,q)):
        for _ in range(times):
            states = {state | sum(1<<i for i in range(4) if x>>i&1 != bit)
                      for x in range(16) if op>>x&1 == bit for state in states}
    return 15 in states


def verify_rules(lo,hi,rules):
    for p,q in product(range(5),repeat=2):
        assert breaches(lo,hi,p,q) == any(a<=p and b<=q for a,b,_ in rules)
    for a,b,path in rules:
        assert a == sum(x for x,_ in path) and a+b==len(path)
        occupied = 0
        for y,deviations in path:
            assert deviations and not occupied & deviations
            occupied |= deviations
            for word in range(16):
                if (word^(15*y)) & ~deviations == 0:
                    assert lo>>word&1 == hi>>word&1 == y
        assert occupied==15


def inspect(cell, rows, n, goal, wires, tree):
    # Physical charge per distinct executed node within each submitted
    # circuit. No cache shared across external questions.
    stats = [0,0,0]
    for j,row in enumerate(rows):
        branch = tree
        steps = 0
        while True:
            @lru_cache(None)
            def fire(i):
                if i<n:
                    return row>>i&1
                args = wires[i-n]
                assert all(0<=k<i for k in args)
                word = sum(fire(k)<<u for u,k in enumerate(args))
                stats[0] += 1
                return cell>>word&1
            v = fire(branch[0])
            fire.cache_clear()
            if len(branch)==1:
                assert v == goal>>j&1
                break
            steps += 1
            branch = branch[1+v]
        stats[1] += steps
        stats[2] = max(stats[2],steps)
    return stats


def impossible(cell,rows,n,y,bad):
    assert bad and bad < (1<<len(rows))
    assert all(any(bad>>j&1 and (x>>i&1)!=(y>>j&1) for j,x in enumerate(rows))
               for i in range(n))
    p = (y&bad).bit_count()
    assert not breaches(cell,cell,p,bad.bit_count()-p)


@lru_cache(None)
def bank(cell):
    _,_,last = oracle(list(range(1,7)),3,[[cell>>x&1 for x in range(16)]])
    return tuple(sorted(last))


def check():
    from audit_vantage import ROOT,open_record
    assert __debug__
    e = json.loads(Path(__file__).with_name('hinge_cases.json').read_bytes())
    payload = open_record((ROOT/'hinge.holo').read_bytes(),e['pin'],'compass.hinge.v1')
    assert len(e['worlds'])==166
    total = 0
    for leaf,entries in e['jobs'].items():
        lib = payload['leaves'][leaf]
        lo,hi = lib['interval']
        verify_rules(lo,hi,lib['rules'])
        possible = [t for t in e['worlds'] if t&lo==lo and t&hi==t]
        assert possible and lo in possible and hi in possible
        total += len(possible)
        for t in possible:
            verify_rules(t,t,lib['rules'])
            for y,(height,tree,wires) in enumerate(entries['small']):
                assert adaptive(bank(t),63,y)==height
                assert inspect(t,list(range(1,7)),3,y,wires,tree)[2]==height
            for (rows,n,y),(index,bad,wires) in zip(e['transfer'],entries['large'],strict=True):
                if bad:
                    impossible(t,rows,n,y,bad)
                else:
                    inspect(t,rows,n,y,wires,[index])
    assert total==len(e['worlds'])
    print('verified',total,'tables,',len(e['jobs']),'stopping regions,',
          64*total,'adaptive goals,',len(e['transfer'])*total,'large repairs')


if __name__=='__main__':
    check()
