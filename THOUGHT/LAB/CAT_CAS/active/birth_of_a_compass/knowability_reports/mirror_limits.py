"""Recover pre-purchase guarantees independently from transcript cells.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous string services
CARRIER: catalytic_tape
REPRO: python3 -B audit_mirror.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, forecasting distinctions under inferred correspondences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from itertools import combinations
from collections import Counter,defaultdict
from pathlib import Path
import json

from mirror import ABC
from audit_mirror import response


def verify(row):
    log = row['arms']['live']['log']
    refs = row['refs']
    n = len(refs)
    before = {}
    totals = Counter()
    banned = set()
    for i,item in enumerate(log):
        word = item['word']
        col = item['reply']
        assert col==[response(row['family'],ref,word) for ref in refs]
        if item['pred']:
            g = item['op']
            assert g not in banned
            perm = str.maketrans(ABC,g)
            overlap = [w for w in before if w.translate(perm) in before]
            source = log[item['parent']]
            target = defaultdict(list)
            hist = defaultdict(Counter)
            for j in range(n):
                left = tuple(before[w][j] for w in overlap)
                right = tuple(before[w.translate(perm)][j] for w in overlap)
                hist[left][source['reply'][j]] += 1
                target[right].append(j)
            actual = item['pred']['hist']
            assert {tuple(b):dict(hist[a]) for a,b in target.items()}=={
                tuple(ids):dict(counts) for ids,counts in actual}
            forced = set()
            fixed = set()
            for key,group in target.items():
                counts = hist[key]
                assert sum(counts.values())==len(group)
                if len(counts)==1:
                    fixed.update(group)
                if max(counts.values())==1:
                    forced.update((a,b) for a,b in combinations(group,2)
                                  if all(v[a]==v[b] for v in before.values()))
            new = set(map(tuple,item['new']))
            if item['matched']:
                totals['forced pairs'] += len(forced)
                totals['new pairs'] += len(new)
                totals['fixed responses'] += len(fixed)
                assert forced<=new and all(a not in fixed and b not in fixed for a,b in new)
                if item['pred']['low']:
                    print('positive',row['family'],i,'forced',sorted(forced),
                          'guarantee',item['pred']['low'],'actual',len(new))
            else:
                banned.add(g)
                assert row['family']==4 and g[0]!='a'
        before[word] = col
    print('family',row['family'],dict(totals))
    return totals


def verify_control(row):
    # Exactly ten ordered distinct pairs touch the suppressed letter.
    aliases = {i for i,p in enumerate(row['refs']) if 'a' in p}
    wall = set(combinations(sorted(aliases),2))
    assert len(wall)==45
    for name,arm in row['arms'].items():
        missed = set(map(tuple,arm['stats']['missing']))
        if name=='reverse':
            end = len(row['refs'])-1
            missed = {(end-b,end-a) for a,b in missed}
        assert wall<=missed
        for a,b in missed-wall:
            x = a if a not in aliases else b
            w = ''.join(row['refs'][x])
            assert response(4,row['refs'][a],w)!=response(4,row['refs'][b],w)
        print(name,'irreducible',len(wall),'also missed',len(missed-wall))


if __name__=='__main__':
    assert __debug__
    rows = list(map(json.loads,Path(__file__).with_name('mirror_stream.jsonl').read_text().splitlines()))
    print('intact',dict(sum((verify(r) for r in rows[:4]),Counter())))
    verify(rows[-1])
    verify_control(rows[-1])
