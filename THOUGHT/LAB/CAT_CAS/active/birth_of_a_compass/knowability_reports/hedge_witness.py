"""Post-run falsifier for a static explanation of every impossible comparison.

FRAME: readout
OFF-FRAME: choosing a lower-cost policy after single-use deployments
CARRIER: catalytic_tape
REPRO: python3 -B hedge_witness.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which trials can settle counterfactual credit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
import json
from pathlib import Path

from hedge_oracle import Game, indices


def cone(n,x):
    return sum(1<<y for y in range(1<<n) if x&y in (x,y))


def losing(n,f):
    # Singleton control game. A response must keep both corners
    # available at every node where the remaining sites could be treated.
    from functools import cache

    @cache
    def block(p,r):
        return bool((f>>p)&(f>>(p|r))&1) and all(
            block(p,r^(1<<i)) or block(p|(1<<i),r^(1<<i)) for i in indices(r))

    return block(0,(1<<n)-1)


def verify():
    assert __debug__
    record = json.loads(Path(__file__).with_name('hedge_stream.json').read_text())
    panel = Counter()
    for _,f,d,_,_,wins,*rest in record['panel']['cases']:
        group = 'fail' if d is None else 'fixed' if d==1 else 'feedback'
        panel[group,'fleets'] += 1
        panel[group,'worlds'] += 2*f.bit_count()
        panel[group,'fixed answers'] += wins
    print(panel)
    for n in range(1,5):
        cones = [cone(n,x) for x in range(1<<n)]
        count = 0
        for f in range(1,1<<(1<<n)):
            static = any(c&f==c for c in cones)
            assert losing(n,f)==static
            count += static
        print('sites',n,'static and recursive blockers',count)
    assert count==record['census']['hist']['None']
    a,b = 32907,33023
    assert {i.bit_count() for i in indices(a)}=={i.bit_count() for i in indices(b)}
    g = Game(4)
    assert g.fixed(a,15^5) and g.depth(a)==1 and g.depth(b) is None
    forbidden = [8,9,10,12,15,17,18,20]
    f = (1<<32)-1-sum(1<<x for x in forbidden)
    # Every unconditional reply vector can be defeated by some assignment.
    assert all(any(y&x in (y,x) for y in forbidden) for x in range(32))
    # Once one control i is known, a different static vector suffices.
    for i,x in enumerate([6,5,3,3,24]):
        assert all(f>>y&1 for y in indices(cone(5,x)) if not (x^y)>>i&1)
    assert losing(5,f) and Game(5).depth(f) is None
    print('five sites',f,'no static blocker, first-control blocker verified')


if __name__=='__main__':
    verify()
