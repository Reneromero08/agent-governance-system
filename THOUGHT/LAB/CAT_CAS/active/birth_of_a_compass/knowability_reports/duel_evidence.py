"""Post-run counterfactual audit of individual exclusions and non-unique orders.

FRAME: readout
OFF-FRAME: opaque sequential finite controllers and competing orders
CARRIER: catalytic_tape
REPRO: python3 -B duel_evidence.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, making experiments from rival explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software only, fixed-order streaming promise
"""
from collections import Counter
from itertools import product,takewhile
from math import factorial
from pathlib import Path
import json

from duel import legal


def depth(t,field):
    return sum(1 for _ in takewhile(lambda r:len(r[field])==1,t['live']['trace']))


def ablate(row):
    # On a homogeneous commutative fold each adjacent exchange after
    # the first pair produces another world with identical pair data.
    model = row['live']['program']
    n,q = row['n'],row['q']
    order = [i for i,_ in model['steps']]
    rank = {i:k for k,i in enumerate(order)}
    t, = {tuple(tab) for _,tab in model['steps'][1:]}
    assert all(t[a*q+b]==t[b*q+a] for a,b in product(range(q),repeat=2))
    assert all(t[a]==a for a in range(q))
    changed = Counter()
    unasked = set()
    paid = {tuple(sorted((rank[i],model['single'][i][v]) for i,v in query))
            for query,_ in row['live']['paid']}
    for query,answer in row['live']['paid']:
        active = sorted((rank[i],model['single'][i][v]) for i,v in query)
        def value(seq):
            z = 0
            for _,a in seq:
                z = t[z*q+a]
            return model['names'][z]
        assert value(active)==answer
        # A swap involving an inactive input has no effect. The first two
        # active inputs can be exchanged without changing any later state.
        for j in range(len(active)-1):
            if active[j][0]+1!=active[j+1][0]:
                continue
            alt = active[:]
            alt[j],alt[j+1] = alt[j+1],alt[j]
            if value(alt)!=answer:
                assert len(active)==3 and j==1
                changed[active[j][0]] += 1
                # Exchange the two normalized settings instead of the order.
                # The pair of predictions reverses. Do not call the device.
                other = (active[0],(active[1][0],active[2][1]),(active[2][0],active[1][1]))
                assert value(other)==value(alt)
                assert value([other[0],other[2],other[1]])==answer
                if other not in paid:
                    unasked.add(active[j][0])
    assert set(changed)==set(range(1,n-1))
    assert unasked==set(changed)
    print('adjacent alternatives',row['idx'],len(changed),'hits',
          dict(sorted(Counter(changed.values()).items())),sum(changed.values()),
          'possible substitute probes',len(unasked))


def endpoint(row):
    # Every remaining interval has precisely two choices until a singleton.
    model = row['live']['program']
    line = [i for i,_ in model['steps']]
    # The reconstructed order need not be the original physical line.
    # Infer an orientation from pair tables relative to a terminal choice.
    q = row['q']
    t = model['steps'][-1][1]
    other = [t[b*q+a] for a,b in product(range(q),repeat=2)]
    assert t!=other
    oriented = [line[0]]
    for i,op in model['steps'][1:]:
        assert op in (t,other)
        oriented.insert(len(oriented) if op==t else 0,i)
    for i in range(len(line)):
        for j in range(i+1,len(line)):
            assert legal(model,set(oriented[i:j+1]))==sorted([oriented[i],oriented[j]])
    print('endpoint orders',row['idx'],2**(len(line)-1),'of',factorial(len(line)))


def transfer(rows):
    prior = set()
    cases = cross = local = 0
    for row in rows:
        q = row['q']
        steps = row['live']['program']['steps']
        rank = {s:j for j,(s,_) in enumerate(steps)}
        new = set()
        used = 0
        for phase in row['live']['trace']:
            for i,j,*_ in phase['events']:
                t = steps[max(rank[i],rank[j])][1]
                dual = [t[b*q+a] for a,b in product(range(q),repeat=2)]
                key = bytes(t+dual if rank[i]>rank[j] else dual+t)
                if key in prior:
                    used += 1
                elif key in new:
                    local += 1
                new.add(key)
        prior.update(new)
        cases += used>0
        cross += used
    assert cross+local==sum(t['live']['work'].get('reuse',0) for t in rows)
    print('earlier device uses, devices, within-only, keys',cross,cases,local,len(prior))


def main():
    rows = json.loads(Path(__file__).with_name('duel_stream.json').read_bytes())
    transfer(rows)
    for name in ('live','cold','sham'):
        w = sum((Counter(t[name] if name=='cold' else t[name]['work']) for t in rows),Counter())
        print(name,dict(w),'paid',sum(w['support'+str(i)] for i in range(4)))
    print('pair vs forced',Counter((depth(t,'candidates'),depth(t,'menu')) for t in rows))
    print('grid, packet bytes, shadow',sum(t['grid'] for t in rows),
          sum(t['size'] for t in rows),sum(t['shadow'] for t in rows))
    menus = [e for t in rows for e in t['live']['trace']]
    print('menus, pair-forced, forced',len(menus),sum(len(e['candidates'])==1 for e in menus),
          sum(len(e['menu'])==1 for e in menus))
    print('pairs sufficient, fixed finished',
          sum(all(e['candidates']==e['menu'] for e in t['live']['trace']) for t in rows),
          sum(t['sham']['finished'] for t in rows))
    small = [t for t in rows if 'all' in t]
    print('small',len(small),sum(factorial(t['n']) for t in small),sum(t['q']**t['n'] for t in small))
    for t in small:
        if t['all'][0]!=t['all'][1]:
            print('precedence fails',t['idx'],t['all'])
    for t in rows[93:97]:
        print('large',t['idx'],len(t['live']['paid']),t['live']['work'].get('support3',0),
              sum(len(e['candidates'])==1 for e in t['live']['trace']),depth(t,'menu'))
    for i in (93,95):
        ablate(rows[i])
    for i in (97,98):
        endpoint(rows[i])


if __name__=='__main__':
    assert __debug__
    main()
