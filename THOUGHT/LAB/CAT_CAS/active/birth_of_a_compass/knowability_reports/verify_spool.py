"""Validate sealed rivals and all continuation ranges without using compiler tables.

FRAME: readout
OFF-FRAME: exact reconstruction from anonymous counts of linked events
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_spool.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct new sensors from disagreement about possible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software count oracle with a growing observation window
"""
from collections import Counter, defaultdict


def counts(x,h):
    return Counter((x+x)[i:i+h] for i in range(len(x)))


def read(c, mask):
    assert len(set(mask))==len(mask) and len({len(w) for w in mask})==1
    return sum(c[w] for w in mask)


def constant(previous, mask):
    # For each junction separately, any t that remains connected after fixing
    # that table admits an Euler completion. The other junctions stay free.
    words = list(previous)
    effects = Counter()
    for term in mask:
        effects[term[1:-1]] += 1 if term[0]==term[-1] else -1
    for mid, coef in effects.items():
        if not coef:
            continue
        a,b,c = previous['0'+mid], previous[mid+'0'], previous['1'+mid]
        possible = 0
        for x in range(max(0,b-c), min(a,b)+1):
            cell = {'00':x, '01':a-x, '10':b-x, '11':c-b+x}
            # Weak connectivity suffices because all in and out degrees balance.
            adj = defaultdict(set)
            for u in words:
                for v in words:
                    if u[1:]==v[:-1] and (u[1:]!=mid or cell[u[0]+v[-1]]>0):
                        adj[u].add(v)
                        adj[v].add(u)
            reached = {words[0]}
            todo = list(reached)
            while todo:
                for v in adj[todo.pop()]:
                    if v not in reached:
                        reached.add(v)
                        todo.append(v)
            possible += int(len(reached)==len(words))
        assert possible
        if possible>1:
            return False
    return True


def certify(bits, result, live):
    n = len(bits)
    assert min(bits[i:]+bits[:i] for i in range(n))==result['output']
    tests = {}
    by_width = Counter()
    terms = 0
    last = 0
    for mask, rivals, reply in result['log']:
        h = len(mask[0])
        assert last<=h<=n and all(not set(w)-{'0','1'} for w in mask)
        assert read(counts(bits,h),mask)==reply
        assert bool(rivals)==(live and h!=last)
        by_width[h] += 1
        last = h
        terms += len(mask)
        if not rivals:
            continue
        a,b = rivals
        assert len(a)==len(b)==n and not (set(a+b)-{'0','1'})
        assert counts(a,h-1)==counts(bits,h-1)==counts(b,h-1)
        r,s = counts(a,h),counts(b,h)
        values = [read(r,mask),read(s,mask)]
        assert values[0]!=values[1]
        delta = {w:r[w]-s[w] for w in sorted(set(r)|set(s)) if r[w]!=s[w]}
        assert sum(delta.values())==0
        assert sum(delta.get(w,0) for w in mask)==values[0]-values[1]
        # A single different word already distinguishes them.
        replacement = next(w for w in delta if [w]!=mask)
        assert r[replacement]!=s[replacement]
        tests[h] = dict(delta=delta, substitute=replacement,values=values,reply=reply,
                        mask=mask,depth=1,parents=[])
        if h-1 in tests:
            parent = tests[h-1]
            for j, rival in enumerate(parent['rivals']):
                if parent['values'][j]!=parent['reply'] and constant(counts(rival,h-1),mask):
                    tests[h]['parents'].append(j)
            if tests[h]['parents']:
                tests[h]['depth'] = 1+parent['depth']
        tests[h]['rivals'] = rivals
    if live:
        for v in tests.values():
            del v['rivals']
    return dict(calls=len(result['log']), terms=terms, max_bits=last, stop=result['stop'],
                work=result['evaluations'], connectivity=result['checks'],
                widths={str(k):v for k,v in by_width.items()},
                levels={str(k):v for k,v in tests.items()},
                depth=max((v['depth'] for v in tests.values()),default=0))
