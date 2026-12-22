"""Independent physical checks and privileged reassembly bounds after sealing.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_assay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct adaptive experiments from acquired calibration data
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
from collections import Counter
from functools import cache
from itertools import combinations, permutations
from math import comb

from assay import MODES, TRIPLES, TREES, START, MASKS, optimizer
from verify_alloy import Audit


def check_universe():
    # All possible sequential cut removals, with no binary-tree recurrence.
    found = set()
    for order in permutations(range(1,8)):
        cuts = list(range(9))
        mask = 0
        for x in order:
            p = cuts.index(x)
            mask |= 1<<TRIPLES.index(tuple(cuts[p-1:p+2]))
            cuts.remove(x)
        found.add(mask)
    assert found==set(MASKS)
    for tree in TREES:
        cuts = list(range(9))
        for j in tree:
            a,b,c = TRIPLES[j]
            p = cuts.index(b)
            assert cuts[p-1:p+2]==[a,b,c]
            cuts.remove(b)


def verify_device(obs,bank,device):
    paths = Counter()
    shots = 0
    for who in range(24):
        node = device
        cuts = list(range(9))
        path = ()
        while node:
            j = node[0]
            assert bank>>j&1
            a,b,c = TRIPLES[j]
            p = cuts.index(b)
            assert cuts[p-1:p+2]==[a,b,c]
            cuts.remove(b)
            value = obs[j]>>who&1
            path += (value,)
            node = node[1+value]
        shots += len(path)
        paths[path] += 1
    return sum(comb(n,2) for n in paths.values()),shots


def independent(obs,bank):
    @cache
    def solve(cuts,ids):
        loss = comb(len(ids),2)
        if loss:
            for p in range(1,len(cuts)-1):
                j = TRIPLES.index(cuts[p-1:p+2])
                if bank>>j&1:
                    rest = cuts[:p]+cuts[p+1:]
                    child = sum(solve(rest,tuple(k for k in ids if (obs[j]>>k&1)==v))
                                for v in (0,1))
                    loss = min(loss,child)
        return loss
    value = solve(tuple(range(9)),tuple(range(24)))
    solve.cache_clear()
    return value


def grade(panel,logs):
    audit = Audit(panel)
    obs = tuple(audit.tests[t] for t in TRIPLES)
    optimum = audit.ceiling()[0]
    distances = [sum(1<<j for j,x in enumerate(obs) if (x>>a^x>>b)&1)
                 for a,b in combinations(range(24),2)]
    fixed = min(sum(d&m==0 for d in distances) for m in MASKS)
    assert optimum<=fixed
    scores = {}
    for name in MODES:
        bank = START
        shots = 0
        values = []
        assert len({p['index'] for p in logs[name]})==len(logs[name])==4
        for p in logs[name]:
            i = p['index']
            bank |= MASKS[i]
            assert [obs[j] for j in TREES[i]]==p['replies']
            value,cost = verify_device(obs,bank,p['device'])
            assert value==p['loss']==independent(obs,bank) and value>=optimum
            shots += cost
            values.append(value)
        scores[name] = dict(shots=shots,loss=values)
    bound,clear = optimizer(obs)
    earlier = START
    links = []
    for first,second in zip(logs['live'],logs['live'][1:]):
        after = earlier|MASKS[first['index']]
        actual = second['loss']
        sham = bound(after|MASKS[second['sham']])
        replacement,index = min((bound(earlier|m),i) for i,m in enumerate(MASKS))
        assert replacement==independent(obs,earlier|MASKS[index])
        assert replacement<=min(first['loss'],bound(earlier|MASKS[second['index']]))
        changed = second['index']!=second['sham']
        links.append(dict(single=replacement,index=index,loss=actual,sham=sham,
                          changed=changed,witness=actual<min(fixed,replacement) and changed))
        earlier = after
        clear()
    return dict(scores=scores,links=links,fixed=fixed,optimum=optimum,
                initial=independent(obs,START))
