"""Independent coefficient and query audit. Read sealed bytes only. Never send results to the learner.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash scientist.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
from math import factorial
from pathlib import Path
import json

from scientist_judge import archive, layout, require

HERE = Path(__file__).resolve().parent
RECORDS = HERE / 'scientist_records.json'


def positions(mask):
    return [i for i in range(25) if (mask >> i) & 1]


def raw(mask, order):
    return sum(1 << order[i] for i in positions(mask))


def shape(mask):
    # Allow repeated indices here, since the experimental predictor can be wrong.
    indices = positions(mask)
    return tuple(sorted((tuple(sorted(i//5 for i in indices)),
                         tuple(sorted(i%5 for i in indices)))))


def complementary(shifts):
    """Coefficient of det(B[R,C]) is the sum of complementary shift minors."""
    out, orbits = set(), {}
    for k in range(6):
        axes = list(combinations(range(5),k))
        for i,r in enumerate(axes):
            for c in axes[i:]:
                rr = sorted(set(range(5))-set(r))
                cc = sorted(set(range(5))-set(c))
                active = (not k) ^ (sum(
                    all(s >> (5*a+b) & 1 for a,b in zip(rr,perm))
                    for s in shifts for perm in permutations(cc)) % 2)
                if not active:
                    continue
                members = {sum(1 << (a*5+b) for a,b in zip(rows,p))
                           for rows,cols in {(r,c),(c,r)} for p in permutations(cols)}
                require(len(members) == factorial(k)*(1+(r != c)), 'orbit size')
                require(not (out & members), 'overlapping classes')
                orbits[(r,c)] = len(members)
                out.update(members)
    return out, orbits


def audit():
    cost = json.loads((HERE/'scientist_cost.json').read_bytes())
    require(sha256(RECORDS.read_bytes()).hexdigest() == cost['records_sha256'], 'records')
    records = json.loads(RECORDS.read_bytes())
    train = records['train']
    src = archive(94085)[0][1]
    require(sorted(complementary(src)[0]) == records['source_gold'], 'development law')
    require(train['source']['exact'], 'development')
    sums = {}
    known = {tuple(records['source_gold'])}
    size_hist = Counter()
    total, total_classes, fresh = 0,0,0
    for key, rows in records['groups'].items():
        seed = int(key.split('-')[-1])
        cases = archive(seed)
        for i,(path, shifts) in enumerate(cases):
            law, groups = complementary(shifts)
            if tuple(sorted(law)) in known:
                require(path in records['duplicates'], 'missing duplicate')
                continue
            known.add(tuple(sorted(law)))
            e, = [r for r in rows if r['path'] == path]
            order,_ = layout(seed+100*i)
            require(order == e['order'] and sorted(law) == e['gold'], 'judge difference')
            total += len(law)
            total_classes += len(groups)
            size_hist.update(groups.values())
            for name, a in e['arms'].items():
                found = {raw(m,order) for m in a['terms']}
                seen = {shape(m) for m in found}
                paid = dict(a['paid'])
                require(len(paid) == len(a['paid']) <= 512, 'count')
                def value(x):
                    inp = raw(x,order)
                    return len([m for m in law if inp & m == m]) & 1
                require(all(value(x) == y for x,y in paid.items()), 'transcript')
                require(a['exact'] == (a['finished'] and found == law), 'exactness')
                if 'edits' in a:
                    model = set()
                    for x,m,n in a['edits']:
                        require((m & x) == m, 'shrink')
                        prior = dict(a['paid'][:n])
                        def residual(z):
                            return prior[z] ^ (sum(z&term == term for term in model) % 2)
                        require(residual(x) and residual(m), 'contradiction')
                        require(all(not residual(m ^ (1<<b)) for b in positions(m)), 'neighbor')
                        model.symmetric_difference_update([m])
                    require(model == set(a['terms']), 'lineage')
                sums.setdefault(name,Counter()).update(
                    calls=len(paid),exact=int(a['exact']),true_terms=len(found & law),
                    false_terms=len(found-law),seen_classes=len(seen & groups.keys()),
                    false_classes=len(seen-groups.keys()))
                if name == 'learned':
                    print(e['seed'],len(paid),len(found & law),'/',len(law),
                          'classes', len(seen & groups.keys()),'/',len(groups),
                          'missed', sorted(groups.keys()-seen))
                    if a['exact']:
                        test = e['new_test']
                        require(not set(test['x']).intersection(paid), 'old challenge')
                        require([value(x) for x in test['x']] == test['observed'] == test['pred'],
                                'fresh response')
                        fresh += 1
    print('Terms',total,'classes',total_classes,'sizes',dict(size_hist),'fresh',fresh)
    for name,v in sorted(sums.items()):
        print(name,dict(v))


if __name__ == '__main__':
    audit()


def registry_view():
    """Gate schema requires nonnegative signal. Never give credit to a reversed effect."""
    pairs = json.loads((HERE/'scientist_pairs.json').read_text())
    for row in pairs['rows'].values():
        row['signal'] = max(0, row['signal'])
    return pairs


if __name__ == '__main__':
    require(registry_view() == json.loads((HERE/'scientist_gate.json').read_text()),
            'registry differs from signed results')
