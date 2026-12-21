"""Independently verify the program, depths, predictions and mirrored transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B replay_transport.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a reusable challenge from earlier predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic tables, unbounded size only in the proof
"""
import json
from pathlib import Path
from itertools import product
from collections import Counter
from audit_transport import cases, evaluate as grade, load_laws, summarize
from replay_growth import parse, evaluate


def induction():
    src = Path(__file__).with_name('growth_results.json')
    models = [row['cold']['model'] for row in json.loads(src.read_text())['worlds'][:216]]
    laws = load_laws()
    for name in ('native','mirror'):
        tables = []
        for m in models:
            t = m['table']
            tables.append((t if name=='native' else list(zip(*t)),m['stocks']))
        slot,expected = laws[name][0]
        # Exhibit a collision on the opposite side which no word can undo.
        assert any(len(set(v))<len(t) for t,_ in tables
                   for v in (t if slot==0 else zip(*t)))

        def fits(word):
            for t,(a,b) in tables:
                for x,r in product(range(len(t)),repeat=2):
                    y = t[x][r] if slot==0 else t[r][x]
                    for op in word:
                        z = [r,r,a,a,b,b][op]
                        y = t[y][z] if op%2==0 else t[z][y]
                    if y!=x:
                        return False
            return True
        hits = [''.join(map(str,w)) for k in range(len(expected)+1)
                for w in product(range(6),repeat=k) if fits(w)]
        print(name,'shortest and ties',hits)
        assert hits==[expected]


def path_check(w,run):
    # Direct AST evaluation. Saturate the relation one pair at a time.
    def f(x,y):
        return w[y][x]
    def read(q,x=None):
        return evaluate(parse(q),f,x)
    model = run['model']
    if model:
        a,b = model['stocks']
        rel = [(0,a),(1,b)]
        def join(x,y):
            return f(x[0],y[0]),model['table'][x[1]][y[1]]
        for x in rel:
            for y in rel:
                for p in (join(x,y),join(y,x)):
                    if p not in rel:
                        rel.append(p)
        ok = all(int(x==0)==model['lamp'][pred] for x,pred in rel)
        assert ok==(run['miss'] is None)
        if not ok:
            m = run['miss']
            assert model['lamp'][evaluate(parse(m),lambda x,y:model['table'][x][y])] != int(read(m)==0)
    else:
        assert run['miss']=='cap'
    if 'strict' not in run:
        return
    states = [0,1]
    for x in states:
        for y in states:
            for z in (f(x,y),f(y,x)):
                if z not in states:
                    states.append(z)
    # Successive observational equivalences, allowing both argument positions.
    labels = {x:int(x==0) for x in states}
    levels = [labels]
    while True:
        new = {x:(labels[x],tuple((labels[f(x,z)],labels[f(z,x)]) for z in states))
               for x in states}
        ids = list(new.values())
        finer = {x:ids.index(key) for x,key in new.items()}
        if len(set(finer.values()))==len(set(labels.values())):
            break
        levels.append(finer)
        labels = finer

    def depth(node):
        if type(node) is str:
            return 0 if node=='?' else -10000
        return 1+max(map(depth,node))
    for i,s in enumerate(run['steps'],1):
        x,y = map(read,s['witness'])
        assert next(j for j,c in enumerate(levels) if c[x]!=c[y])==s['minimum']
        assert depth(parse(s['probe']))==s['actual']
        assert s['probe']==run['probes'][i]
        for j,q in enumerate(run['probes'][:i+1]):
            assert ((read(q,x)==0)!=(read(q,y)==0))==(j==i)
    if run['rejection']:
        item = run['rejection']
        old = run['probes'][item['parent']]
        assert len({read(old,read(x))==0 for x in item['inputs']})==2
        assert len({read(item['attempt'],read(x))==0 for x in item['products']})==1


def main():
    induction()
    data = grade(load_laws())
    saved = json.loads(Path(__file__).with_name('transport_results.json').read_text())
    assert json.loads(json.dumps(summarize(data)))==saved
    by_id = {(group,i):w for group,i,w in cases()}
    counts = Counter()
    for group,arms in data.items():
        for arm,rows in arms.items():
            for i,r in rows:
                w = by_id[group,i]
                path_check(tuple(zip(*w)) if arm in ('mirror','mismatch') else w,r)
                counts['runs'] += 1
                if arm in ('live','mirror'):
                    counts['witnesses'] += len(r['steps'])
        assert saved[group]['live']['status']==saved[group]['direct']['status']
        assert saved[group]['live']['status']==saved[group]['mirror']['status']
    print(dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    main()
