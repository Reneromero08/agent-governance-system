"""Independent mask census and cost accounting from the sealed trial.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_prism.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of multi-outcome measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software meters with explicit prices, no hardware claim
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def contrast(n, mask):
    # A product of reflections on the line, evaluated from the right.
    word = ''.join('xy' if i in mask else 'x' for i in range(n))
    a = sum(1 if j%2 == 0 else -1 for j,v in enumerate(word) if v=='y')
    odd = len(word)%2
    length = abs(2*a-odd)
    stack = []
    for v in word:
        if stack and stack[-1]==v:
            stack.pop()
        else:
            stack.append(v)
    assert len(stack)==length
    return length - odd


def census():
    for n in (2,4,6,8):
        paths = {():1}
        steps = defaultdict(list)
        minimum = {}
        for k in range(n+1):
            for mask in combinations(range(n),k):
                delta = contrast(n,mask)
                assert 0 <= delta <= 2*k and delta%2 == 0
                minimum.setdefault(delta,k)
                if delta == 2*k:
                    if k:
                        paths[mask] = sum(paths.get(mask[:i]+mask[i+1:],0) for i in range(k))
                    steps[k].append(mask)
            assert tuple(range(k)) in steps[k]
        assert minimum == {2*k:k for k in range(n+1)}
        print('clock', n, 'number of maximum contrasts by depth',
              [len(v) for v in steps.values()], 'nested paths',paths[tuple(range(n))])
        # Count full paths remaining if a single interior prefix mask is removed.
        for block in range(1,n):
            allowed = {():1}
            for k in range(1,n+1):
                for mask in steps[k]:
                    if mask!=tuple(range(block)):
                        allowed[mask]=sum(allowed.get(mask[:i]+mask[i+1:],0) for i in range(k))
            print('skip mask',block,'paths',allowed[tuple(range(n))])


def audit():
    payload = (ROOT/'prism_stream.jsonl').read_bytes()
    assert sha256(payload).hexdigest() == 'd20363afdf5bdb88e1fc1ad665599a3298ad0cd44b992e671bb5dc8ae5a5cfb2'
    rows = list(map(json.loads,payload.splitlines()))
    paired = json.loads((ROOT/'prism_pairs.json').read_bytes())
    assert len(rows)==150
    for offset in (0,50,100):
        study = rows[offset]['discovery']
        records = rows[offset+1:offset+49]
        summary = rows[offset+49]
        gate = paired['rows'][summary['name']]
        for h, codes in study['codes'].items():
            for k,(mask,neutral,delta) in enumerate(codes):
                assert mask == list(range(k))
                assert delta == contrast(int(h),mask) == 2*k and neutral==k%2
        setup = study['cost']
        assert setup['pulses'] + 32*setup['reads']==7198
        paid = Counter()
        for mode,t in summary['totals'].items():
            tax = mode not in ('balanced','binary','pair','halves','analytic')
            calls = pulses = 0
            for row in records:
                o = row['outcomes'][mode]
                assert len(bytes.fromhex(o['replies']))==o['reads']
                calls += o['reads']
                pulses += o['pulses']
                assert o['routes']==7*o['pulses']
            assert t['pulses']==pulses+tax*setup['pulses']
            assert t['reads']==calls+tax*setup['reads']
            paid[mode]=32*t['reads']+t['pulses']
            assert paid[mode]==t['value']
        assert gate['candidate']['value']==paid['live']
        assert gate['baseline']['value']==min(paid[k] for k in ('pair','halves','binary','balanced'))
        assert paid['live']-paid['analytic']==7198
        for r in records:
            t=r['outcomes']
            assert t['live']==t['rename']==t['analytic']==t['8']
        print(summary['name'],'direct gap',paid['balanced']-paid['live'])
        print('depth, changed traces, saved, maps cheaper, maps dearer')
        for i in range(1,8):
            a,b = str(i),str(i+1)
            bill = lambda v:v['pulses']+32*v['reads']
            batches = [r['outcomes'] for r in records]
            changes = [bill(t[a])-bill(t[b]) for t in batches]
            assert sum(changes)==paid[a]-paid[b]
            print(i+1,sum(t[a]['trace']!=t[b]['trace'] for t in batches),
                  sum(changes),sum(x>0 for x in changes),sum(x<0 for x in changes))
        print('plan',summary['planner']['live']['choices'].get('17'))


if __name__ == '__main__':
    assert __debug__
    census()
    audit()
