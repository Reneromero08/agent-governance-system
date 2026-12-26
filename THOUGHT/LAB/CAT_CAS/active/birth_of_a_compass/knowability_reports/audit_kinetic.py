"""Independent check using complementary minors and the exact matching partition.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash kinetic.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import comb
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
ARCHIVES = HERE.parent/'neon_compass_aids/catos/v4/frontier'


def ensure(flag):
    if not flag:
        raise ValueError('inconsistent trace')


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':')).encode('ascii')


def minor(h, m, rows, cols):
    # Rank by an independent XOR basis on selected rows and columns.
    mask = sum(1 << j for j in cols)
    pivots = {}
    for i in rows:
        v = (h >> (m*i)) & mask
        while v and v.bit_length() in pivots:
            v ^= pivots[v.bit_length()]
        if not v:
            return 0
        pivots[v.bit_length()] = v
    return 1


def law(key):
    name, *keys = key.split('/')
    item = json.loads((ARCHIVES/(name+'_results.json')).read_bytes())
    for k in keys:
        item = item[k]
    shifts = [int(s,16) for s in item]
    return shifts + [0]*(len(shifts)%2)


def schedule(m, layout):
    axes = range(m)
    groups = []
    for d in range(m+1):
        for rows in combinations(axes,d):
            for cols in combinations(axes,d):
                family = sorted(sum(1 << layout.index(i*m+j) for i,j in zip(rows,perm))
                                for perm in permutations(cols))
                groups.append((family,set(axes)-set(rows),set(axes)-set(cols)))
    return sorted(groups, key=lambda g:(g[0][0].bit_count(),g[0][0]))


def exact_law(m, h, groups):
    # Store the coefficient for the complete matching class before expanding.
    poly = set()
    for family,rows,cols in groups:
        if (sum(minor(v,m,rows,cols) for v in h) + (family == [0])) % 2:
            poly.update(family)
    return poly


def inspect(m, panel, receipt, seed):
    layout = list(range(m*m))
    Random(seed).shuffle(layout)
    groups = schedule(m,layout)
    ensure(len(groups) == comb(2*m,m))
    candidate = panel['calibration']['candidate']
    labels = dict.fromkeys((1 << i)|(1 << j) for i,j in combinations(range(m*m),2))
    for x in labels:
        labels[x] = 0
    for t, h in enumerate(candidate['history'][:-6]):
        for x in h['positives']:
            labels[x] |= 1 << t
    # Independent full schedule must match the stored program, including labels.
    payload = dict(program=[a for a,_,_ in groups], labels=sorted(labels.items()), substrate=receipt)
    ensure(sha256(encode(payload)).hexdigest() == candidate['seal'])
    zeros = {x for x,s in labels.items() if not s}
    graph_seen = {x for h in panel['calibration']['graph']['history'] for x in h['positives']}
    actual_pairs = {x for a,_,_ in groups if a[0].bit_count()==2 for x in a}
    ensure(graph_seen == set(labels)-zeros == actual_pairs)
    kept = {g[0] for g,_,_ in groups}
    arms = panel['arms']
    for name, arm in arms.items():
        ensure(arm['paid'] == arm['calibration']+sum(c['queries'] for c in arm['cases']))
        ensure(arm['det_calls'] == arm['calibration']+sum(c['queries']*len(law(c['key']))
                                                   for c in arm['cases']))
    for idx,c in enumerate(arms['candidate']['cases']):
        h = law(c['key'])
        terms = exact_law(m,h,groups)
        ensure(sha256(encode(sorted(terms))).hexdigest() == c['output_sha'])
        ensure(len(terms) == c['terms'] and len(dict(c['answers'])) == len(kept))
        ensure({x for x,y in c['answers']} == kept)
        for x,y in c['answers']:
            ensure(sum(x & v == v for v in terms) % 2 == y)
        for arm in ('first','positive','graph'):
            other = arms[arm]['cases'][idx]
            ensure(other['answers'] == c['answers'] and other['output_sha'] == c['output_sha'])
        ensure(sum(t.bit_count() >= 3 and t not in kept for t in terms) == c['copied'])
        ensure(arms['remove']['cases'][idx]['output_sha'] == c['output_sha'])
        print(m,idx+1, 'terms',len(terms),'orders',sorted({x.bit_count() for x in terms}),
              'copied',c['copied'])
    print(m,'null pairs',len(zeros),'classes',len(kept),'monomials',sum(len(a) for a,_,_ in groups))


if __name__ == '__main__':
    data = json.loads((HERE/'kinetic_records.json').read_bytes())
    for size,seed in ((5,97086),(6,98086)):
        inspect(size,data['panels'][str(size)],data['substrate'],seed)
    print('Both stored programs match the complete matching partition.')
    print('All three fixed arms used identical target probes and answers.')
