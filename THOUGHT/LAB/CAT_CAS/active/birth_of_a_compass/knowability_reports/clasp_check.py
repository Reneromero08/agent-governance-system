"""Direct finite oracle. No learner imports.

FRAME: readout
OFF-FRAME: one installed monotone cell on anonymous binary modes
CARRIER: catalytic_tape
REPRO: python3 -B clasp_check.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, when feedback changes the available language
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
from pathlib import Path
import json


def truth(program):
    def call(k,x):
        while program[k] >= 0:
            k += str((x>>program[k])&1)
        return -program[k]-1
    return {k[:-1]:[call(k,x) for x in range(16)] for k in program if k.endswith('/')}


def inventory(tables):
    return {k:v for k,v in tables.items() if (v[0],v[15])==(0,1)
            and all(not v[x] or v[y] for x in range(16) for y in range(16) if x&y==x)}


def oracle(rows,n,ops):
    raw = {tuple(x>>i&1 for x in rows) for i in range(n)}
    bank = set(raw)
    before = set()
    first = None
    while True:
        items = tuple(bank)
        for inputs in product(items,repeat=4):
            if all(w in before for w in inputs):
                continue
            idx = [a+2*b+4*c+8*d for a,b,c,d in zip(*inputs)]
            for op in ops:
                bank.add(tuple(op[x] for x in idx))
        if first is None:
            first = bank.copy()
        if len(bank)==len(items):
            break
        before = set(items)
    def as_masks(lines):
        return {sum(v<<i for i,v in enumerate(row)) for row in lines}
    return tuple(map(as_masks,(raw,first,bank)))


@lru_cache(None)
def adaptive(available,domain,y):
    if any(domain & (z^y) == 0 for z in available):
        return 0
    return 1+min(max(adaptive(available,domain&z,y),adaptive(available,domain&~z,y))
                 for z in available if domain&z and domain&~z)


def independent(n,rows,goals):
    # Enumerate possible failure-branch probe sets independently of
    # the constructive conflict solver. No synthesis or history supplied.
    if n == 64:
        assert rows == [1<<i for i in range(n)] and goals == [(1<<n)-1]
        return n-1
    groups = [[x for i,x in enumerate(rows) if y>>i&1] for y in goals]
    for k in range(n+1):
        for taps in combinations(range(n),k):
            tested = sum(1<<a for a in taps)
            for group in groups:
                common = (1<<n)-1
                for x in group:
                    if not tested & x:
                        common &= x
                if not common:
                    break
            else:
                return k
    raise AssertionError('no finite solution')


def validate(lib,n,rows,targets,solution):
    f = lib['table']
    p,port = lib['guards'][0]
    assert p==1 and all(not v or x>>port&1 for x,v in enumerate(f))
    order = solution['order']
    counts = Counter()
    assert len(set(order))==len(order) and all(0<=j<n for j in order)
    visits = [0]*len(solution['branches'])
    tape = bytearray([157])
    def tap(value):
        tape[0] ^= value
        out = tape[0]^157
        tape[0] ^= value
        assert tape[0]==157
        return out
    for i,x in enumerate(rows):
        bits = [x>>j&1 for j in range(n)]
        # All reads may be sent simultaneously. Also evaluate lazy cost.
        at = next((a for a,j in enumerate(order) if tap(bits[j])),len(order))
        visits[at] |= 1<<i
        counts['lazy'] += min(at+1,len(order))
        counts['static'] += len(order)
        branch = solution['branches'][at]
        for row in branch['wires']:
            assert len(row)==4 and all(0<=w<len(bits) for w in row)
            key = sum(bits[w]<<a for a,w in enumerate(row))
            bits.append(f[key])
            counts['inspections'] += lib['reads'][key]
            counts['gates'] += 1
        result = [bits[j] for j in branch['outputs']]
        assert result == [y>>i&1 for y in targets]
    assert visits == [b['domain'] for b in solution['branches']] and all(visits)
    counts['stored'] = sum(len(b['wires']) for b in solution['branches'])
    counts['rows'] = len(rows)
    return counts


def check():
    from audit_vantage import ROOT,open_record,digest
    assert __debug__
    capsule = (ROOT/'folio.holo').read_bytes()
    tables = truth(open_record(capsule,'c65532ef119175673c6c53d53ddb694d7468f036aea2964e486466732b110d7f',
                               'compass.folio.v1'))
    event = json.loads(Path(__file__).with_name('clasp_cases.json').read_bytes())
    lib = event['lib']
    assert tables[lib['name']]==lib['table']
    codes = open_record(capsule,digest(capsule),'compass.folio.v1')
    for x,h in enumerate(lib['reads']):
        key = lib['name']+'/'
        for _ in range(h):
            key += str(x>>codes[key]&1)
        assert codes[key] == ~lib['table'][x]
    packed = (ROOT/'clasp.holo').read_bytes()
    assert open_record(packed,event['pin'],'compass.clasp.v1') == lib
    ops = list(inventory(tables).values())
    allrows = list(range(1,7))
    raw,first,bank = oracle(allrows,3,ops)
    totals = Counter()
    for e in event['cases']:
        n,rows,goals = e['n'],e['rows'],e['goals']
        if n==3:
            domain = sum(1<<(x-1) for x in rows)
            y = sum(((goals[0]>>i)&1)<<(x-1) for i,x in enumerate(rows))
            d = adaptive(tuple(bank),domain,y)
        else:
            d = independent(n,rows,goals)
        assert len(e['solution']['order']) == d
        totals.update(validate(lib,n,rows,goals,e['solution']))
    assert totals == Counter(event['totals'])
    print('checked',len(event['cases']),dict(totals),'semantic sizes',len(raw),len(first),len(bank))


if __name__ == '__main__':
    check()
