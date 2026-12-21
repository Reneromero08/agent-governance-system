"""Diagnose credit on the original paid traces without generating new policies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_lineage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing causal transfer of generated search rules
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic planning in three finite domains, no hardware claim
"""
from collections import Counter
from itertools import permutations
import json
from pathlib import Path
from time import process_time

from audit_lineage import World,FIXED,key,encode
from lineage import Memory,value,search


def audit(rows):
    totals = Counter()
    observations = []
    first_unpaid = []
    for r in rows:
        w = World(*r['identity'])
        actual = r['live']
        alternative = r['fixed']['wrong']
        observations.extend(actual['added'])
        totals['empty'] += int(not actual['added'])
        if not actual['solved']:
            assert not actual['added']
            totals['failed'] += 1
        if actual['solved'] or not alternative['solved']:
            continue
        totals['missed'] += 1
        traces = []
        for record in (actual,alternative):
            log = []
            def lookup(s,j):
                v = w.ref(s,w.actions[j])
                log.append((s,j,v))
                return v
            t = search(w.start,w.goal,len(w.actions),lookup,record['before'])
            assert key(log)==record['observations'] and list(t.path)==record['path']
            traces.append(log)
        seen = {(s,j) for s,j,_ in traces[0]}
        unseen = [(i,s,j) for i,(s,j,v) in enumerate(traces[1],1) if (s,j) not in seen]
        assert unseen
        first_unpaid.append((r['index'],unseen[0][0]))
    print('outcomes',dict(totals),'unobserved calls',first_unpaid)
    for p in (FIXED['wrong'],FIXED['distance'],rows[-1]['live']['after']):
        loss = sum((value(p,a),not early)>=(value(p,b),early)
                   for a,b,early in observations)
        print('retrospective',p,loss,len(observations))
    # Two possible action branches share the same cost, and features can
    # reverse their numerical comparison under a mere relabeling.
    names = tuple(range(7))
    mean = Counter()
    examples = {}
    for perm in permutations(names):
        d = [sum(abs(perm[i]-perm[j]) for i,j in enumerate(order))
             for order in [(1,0,2,3,4,5,6),(0,1,2,3,4,6,5)]]
        mean.update(dict(enumerate(d)))
        examples.setdefault((d[0]>d[1])-(d[0]<d[1]),perm)
    assert len(examples)==3 and mean[0]==mean[1]==5040*16//3
    print('arbitrary names',examples,dict(mean))


def costs(rows):
    modes = ['live','primitives',*FIXED]
    for mode in modes:
        mem = Memory() if mode not in FIXED else Memory(active=FIXED[mode])
        totals = Counter()
        for d in range(3):
            by = [r.get(mode) or r['fixed'][mode] for r in rows if r['identity'][0]==d]
            print(mode,d,sum(x['solved'] for x in by),sum(x['bill'] for x in by))
        cpu = process_time()
        for row in rows:
            result,mem = World(*row['identity']).execute(mem,learn=mode not in FIXED,
                                                      primitive=mode=='primitives')
            assert encode(result)==encode(row.get(mode) or row['fixed'][mode])
            totals.update({k:result[k] for k in ('bill','queries','restore_cells')})
            totals['deploy'] += len(result['path'])
            for k in ('comparisons','arithmetic'):
                totals[k] += result['revision'].get(k,0)
            totals['peak'] = max(totals['peak'],result['revision'].get('peak_scalar_slots',0))
        print(mode,'cpu including checks',round(process_time()-cpu,4),dict(totals))
    extra = [x for r in rows for k in ('interventions','carried') for x in r[k].values()]
    print('extra replays',len(extra),sum(x['bill'] for x in extra))


if __name__ == '__main__':
    records = list(map(json.loads,Path(__file__).with_name('lineage_stream.jsonl').read_text().splitlines()))
    assert len(records)==54 and __debug__
    audit(records)
    costs(records)
