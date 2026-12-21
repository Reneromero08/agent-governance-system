"""Audit the frozen choices and exhibit opposite optima at identical information.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B regret_bound.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning the stopping point from reconstructed worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments with priced references
"""
from collections import Counter,defaultdict
from itertools import product
from growth import mix
from itertools import combinations
import json
from access import run
from audit_reference import Lab,load_law
from audit_regret import HERE,stream


def main():
    data = [json.loads(s) for s in (HERE/'regret_stream.jsonl').read_text().splitlines()]
    scores = json.loads((HERE/'regret_pairs.json').read_text())['rows']
    groups = defaultdict(list)
    law = load_law()
    history = {'live':defaultdict(list),'pool':defaultdict(list)}
    for r,(panel,t,p,w) in zip(data,stream(),strict=True):
        assert (r['panel'],r['t'],r['price'])==(panel,t,p)
        lab = Lab(w,'abc')
        prefix = run(lab,'abc',law,policy='withhold')
        transcript = tuple(lab.answers.items())
        assert (prefix['status']=='open')==bool(r['info']['live']['key'])
        if prefix['status']=='open':
            groups[panel,transcript].append(r)
        r['bills'] = {}
        for a,((q,o,b,_),_) in r['arms'].items():
            r['bills'][a] = q+o+b*p+sum(r['info'].get(a,{}).get('meter',[])[:2])
        r['vector'] = [r['bills'][str(i)] for i in range(7)]
        for a,z in r['info'].items():
            if not z['key']:
                assert z['choice']==0 and not any(z['meter'])
                continue
            past = history[a][tuple(z['key']) if a=='live' else ()]
            costs = [sum(q+o+b*p for q,o,b,_ in records)
                     for records in zip(*past)] if past else [0]*7
            assert z['choice']==costs.index(min(costs))
            past.append([r['arms'][str(i)][0] for i in range(7)])
    print('strict depth',Counter(r['depth'] for r in data))
    print('open',sum(map(len,groups.values())),'replays',
          sum(len(r['info']['live']['menu'])+1 for g in groups.values() for r in g))
    for a in ('live','pool','0','prepay','pairs'):
        print(a,'physical',list(map(sum,zip(*(r['arms'][a][0] for r in data)))))
        if a in history:
            meters = [r['info'][a]['meter'] for r in data]
            print('virtual',list(map(sum,zip(*meters))),'peak bytes',max(m[-1] for m in meters),
                  'cached reads',sum(r['info'][a]['reused'] for r in data))
    for panel,score in scores.items():
        rows = [r for r in data if r['panel']==panel]
        totals = {a:sum(r['bills'][a] for r in rows) for a in rows[0]['arms']}
        assert totals.pop('live')==96*score['candidate']['value']
        assert min(totals.values())==96*score['baseline']['value']
        print(panel,'min lamps',sum(r['minimum'] for r in rows),
              'paid',sum(r['arms']['live'][0][2] for r in rows),
              'choices',Counter(r['info']['live']['choice'] for r in rows),
              'gross',sum(r['vector'][r['info']['live']['choice']] for r in rows),
              'clairvoyant',sum(min(r['vector']) for r in rows),
              'closed',sum(not r['info']['live']['key'] for r in rows),
              'cheaper prepay on closed',sum(not r['info']['live']['key'] and
                  r['bills']['prepay']<r['vector'][0] for r in rows))
        conflicts = []
        for (name,transcript),g in groups.items():
            if name!=panel:
                continue
            for x,y in combinations(g,2):
                a,b = x['vector'],y['vector']
                excess = min(i+j for i,j in zip(a,b))-min(a)-min(b)
                if excess:
                    conflicts.append((excess,x['t'],y['t'],a,b,len(transcript)))
        print('incompatible pairs',len(conflicts),'largest joint regret',
              max(conflicts,default=None))


def witness():
    # Post hoc existence proof restricted to two possible worlds.
    # Reuse observations, even when the eventual complete plan asks again.
    worlds = [w for panel,t,_,w in stream() if panel=='eight8192' and t in (3,19)]
    layers = [list('abc')]
    labs = [Lab(w,'abc') for w in worlds]
    for n in range(3):
        if n:
            layers.append([mix(x,y) for j in range(n)
                           for x,y in product(layers[j],layers[n-1-j])])
        gaps = {}
        for q in layers[n]:
            pair = [lab.read('a',q) for lab in labs]
            if pair[0]!=pair[1]:
                gaps[q] = pair
        assert bool(gaps)==(n==2)
        print(n,len(layers[n]),gaps)
    assert '+a+bc' in gaps


if __name__=='__main__':
    main()
    witness()
