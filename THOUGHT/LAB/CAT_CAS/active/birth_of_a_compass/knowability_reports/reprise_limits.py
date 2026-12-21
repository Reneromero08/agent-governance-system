"""Check the common-second-test criterion and the sharp phase counterfamily.

FRAME: readout
OFF-FRAME: identifying an original state from destructive experiments
CARRIER: catalytic_tape
REPRO: python3 -B audit_reprise.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning observational partitions into new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter
from itertools import groupby
import json
from audit_reprise import ROOT,all_words
from reprise import traces,splitmask,adaptive,static,generate


def analyze():
    events = [json.loads(x) for x in (ROOT/'reprise_stream.jsonl').read_text().splitlines()]
    assert events.pop()['withheld']
    groups = Counter()
    clashes = set()
    example = None
    runs = Counter()
    links = Counter()
    for g in events:
        m = g['model']
        menu = g['menu']
        full = all_words(m)
        n = len(m['lamp'])
        assert len(full)==g['full']
        values = {w:traces(m,w) for w in set(full.values())|set(menu)}
        def finer(v,w):
            return all(len({y for x,y in zip(values[v],values[w]) if x==t})==1
                       for t in set(values[v]))
        assert all(any(finer(v,w) for v in menu) for w in full.values())
        single = any(len(set(x))==n for x in values.values())
        compatible = []
        for w in menu:
            # Strongest test of nonintersection uses every attainable word class.
            blocks = [tuple(i for i,y in enumerate(values[w]) if y==v)
                      for v in sorted(set(values[w]))]
            choices = [{q for q in full.values() if len({values[q][i] for i in B})==len(B)}
                       for B in blocks if len(B)>1]
            common = set.intersection(*choices) if choices else set(full.values())
            groups[bool(all(choices)),bool(common)] += 1
            if common:
                compatible.append((w,min(common,key=lambda q:(len(q),q))))
            if all(choices) and not common:
                clashes.add(g['seed'])
                if example is None:
                    example = (g['seed'],w,[b for b in blocks if len(b)>1],
                               [min(x,key=lambda q:(len(q),q)) for x in choices])
        assert compatible
        for arm in ('live','batch'):
            assert g['arms'][arm]['copies']==(1 if single else 2)
        for k in (1,2):
            flags = [c[k]>g['arms']['live']['copies'] for c in g['cuts']]
            links[k] += sum(flags)
            runs[k] = max(runs[k],max((len(list(block)) for f,block in groupby(flags) if f),default=0))
        for arm in g['arms'].values():
            for rec in arm['records']:
                poss = set(range(n))
                for mask,w,queries in rec['path']:
                    assert mask==sum(1<<i for i in poss)
                    tt = traces(m,w)
                    poss = {i for i in poss if all((q in tt[i])==bit for q,bit in queries)}
                assert poss=={m['reps'].index(rec['answer'])}
    print('openings',groups,'machines with local conflict',sorted(clashes),'example',example)
    print('cuts',sum(len(g['cuts']) for g in events),'losses',links,'longest',runs)
    print('calibration',[(k,sum(g['charges'][k] for g in events),sum(g['cold'][k] for g in events))
                         for k in ('calls','commands','inputs')])
    print('warm more/equal/less',Counter((g['charges']['calls']>g['cold']['calls'])-
                                          (g['charges']['calls']<g['cold']['calls']) for g in events))
    for name in ('live','batch','pair'):
        print(name,{k:sum(g['arms'][name][k] for g in events)
                    for k in ('copies','total','presses','calls','inputs','outputs')})
    print('pair loss',sum(g['arms']['pair']['copies']>g['arms']['live']['copies'] for g in events))
    print('full, frontier',sum(g['full'] for g in events),sum(len(g['menu']) for g in events))


def phase(n):
    # Constructive witnesses for an analytic family, never a scored panel.
    h = n//2
    assert n==2*h and h>=1
    def result(i,shift):
        return (i+shift)%n<h
    patterns = {tuple(result(i,j) for j in range(h)) for i in range(n)}
    assert len(patterns)==n
    boundaries = [{i for i in range(n) if result(i,r)!=result(i-1,r)} for r in range(n)]
    assert all(len(b)==2 for b in boundaries)
    assert len(set.union(*boundaries[:h]))==n
    price = 0
    for i in range(n):
        start,length = 0,n
        steps = 0
        while length>1:
            take = length//2
            r = (h-start-take)%n
            assert result(i,r)==(i<start+take)
            if result(i,r):
                length = take
            else:
                start += take
                length -= take
            steps += 1
        assert i==start
        price = max(price,steps)
    assert price==(n-1).bit_length()
    if n<=16:
        machine = dict(lamp='0'*n+'1',edges=[[(i+1)%n,n if i<h else 0] for i in range(n)]+[[n,0]])
        all_masks = set(all_words(machine))
        claimed = {splitmask(traces(machine,'0'*j+'1')) for j in range(n)}
        assert all_masks==claimed|{splitmask(machine['lamp'])}
        assert len(claimed)==h
        frontier,_ = generate(machine)
        assert set(frontier)==claimed
        assert adaptive(machine,frontier)[0]==price and len(static(machine,frontier))==h
    print('dark positions',n,'fixed',h,'adaptive',price)


if __name__=='__main__':
    assert __debug__
    analyze()
    for n in (2,4,6,8,10,12,16,64,1024):
        phase(n)
