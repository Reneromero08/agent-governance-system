"""How much of the forced order does the learner actually justify?

FRAME: readout
OFF-FRAME: sparse interventions on hidden finite controllers
CARRIER: catalytic_tape
REPRO: python3 -B peel_evidence.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating order constraints from failed predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from audit_peel import worlds,evaluate


def consecutive(choices):
    k = 0
    for legal in choices:
        if len(legal)!=1:
            break
        k += 1
    return k


def constraints(n,steps,failures):
    active = set(range(n))
    count = 0
    for i,_ in reversed(steps[1:]):
        rejected = {h['i'] for h in failures if set(h['need'])<=active}
        assert i not in rejected
        if active-rejected!={i}:
            break
        count += 1
        active.remove(i)
    return count


def sparse_certificate(steps,seen):
    # A restriction to three sensors must preserve the relative order.
    # Use only the singletons, pairs and triples in the recorded probe grid.
    ids = [i for i,_ in steps]
    required = set()
    def read(key):
        key = tuple(sorted((i,v) for i,v in key if v))
        required.add(key)
        return seen[key]
    proof = []
    for k in range(2,len(ids)):
        group = [ids[0],ids[k-1],ids[k]]
        witnesses = []
        for i in group[:2]:
            others = [u for u in group if u!=i]
            for a,b,c in product((1,2),repeat=3):
                other = list(zip(others,(b,c)))
                pre = read(other)
                post = read(other+[(i,a)])
                for v in range(3):
                    key = [(others[0],v)]
                    if read(key)==pre and read(key+[(i,a)])!=post:
                        witnesses.append([i,a,b,c,v])
                        break
                else:
                    continue
                break
        if len(witnesses)!=2:
            return None
        proof.append((group,witnesses))
    return len(proof),len(required)


def main():
    with Path(__file__).with_name('peel_stream.json').open() as f:
        rows = json.load(f)
    panel = Counter()
    for row,(n,r,tree) in zip(rows,worlds(),strict=True):
        run = row['live']
        if run['status']!='compiled':
            continue
        steps = run['model'][1]
        a = constraints(n,steps,run['history'])
        b = consecutive(row['direct']['options'])
        assert a<=b
        panel[a,b] += 1
        if n>6:
            print(row['idx'],'explicit / all',a,b)
        if row['idx']==86:
            # Every point of support <=3 is in the certified learner grid.
            from peel_check import direct
            _,seen,_ = direct(n,3,3,lambda x:evaluate(tree,dict(x)))
            assert len(seen)==run['work']['queries']
            proof = sparse_certificate(steps,seen)
            assert proof is not None and proof[0]==n-2
            print('triple supports, distinct values read in reconstruction',proof)
    print('explicit / all distribution',panel)
    for mode in ('live','cold','thin','fixed'):
        data = [row[mode] for row in rows]
        print(mode,Counter(t['status'] for t in data),
              'invalid',sum(t.get('sparse_errors',0)>0 for t in data),
              'test errors',sum(t.get('wrong',0) for t in data),
              sum((Counter(t['work']) for t in data),Counter()))
    print('direct',sum(t['direct']['reads'] for t in rows),
          sum(t['direct']['tests'] for t in rows),'packet bytes',sum(t['size'] for t in rows))


if __name__=='__main__':
    assert __debug__
    main()
