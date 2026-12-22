"""Check the one-pass invariant and count null refinements exactly.

FRAME: readout
OFF-FRAME: residual order of archived byte streams under local composition
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error linotype_law.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate the next observable by operating on the traces
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from itertools import product,permutations,combinations_with_replacement
from math import comb,factorial as fac,prod,log2
from time import monotonic
import sys

from audit_linotype import ROOT,blocks,open_record,KIND,pack,seal,MODES,read
from linotype import build,join,edges,sides
from linotype_proof import price,ways

PIN = '6116c4398e8de0d289cdaa693496f7a1084d1a2e4e250db642cd8f097dc0d152'


def count(table):
    x,y = (prod(ways(d) for d in g.values()) for g in sides(table))
    assert x==y and price(table)==((x-1).bit_length()+1,0)
    return x


def geometry(old,rules):
    # A type is split only on one end of remaining edges.
    selected = set(rules.values())
    tail,head = {},{}
    for group,direction in zip((tail,head),(1,0)):
        for k,pair in rules.items():
            v = pair[direction]
            group.setdefault(v,Counter())[k] = old[pair]
    assert not set(tail)&set(head)
    sizes = Counter()
    for (x,y),r in old.items():
        sizes[x] += r
    for v,d in (tail|head).items():
        singles = sizes[v]-sum(d.values())
        assert singles>=0
        if singles:
            d[v] = singles
    denom = prod(ways(d) for d in (tail|head).values())
    remain = {k:n for k,n in old.items() if k not in selected}
    return remain,tail,head,denom


def check(old,rules,new):
    remain,tail,head,d = geometry(old,rules)
    cells = defaultdict(Counter)
    for (a,b),r in new.items():
        x = rules[a][1] if a in rules else a
        y = rules[b][0] if b in rules else b
        cells[x,y][a,b] += r
    assert {k:sum(v.values()) for k,v in cells.items()}==remain
    mult = prod(ways(v) for v in cells.values())
    before,after = count(old),count(new)
    assert after*d==before*mult and mult<=d
    return before,after,d,mult


def exact_moments(remain,tail,head,denom):
    # exp(sum over all assignments of log product of refined factorials).
    # Exponents of each factorial from the Newton forward differences.
    power = Counter()
    for (x,y),r in remain.items():
        for j in range(2,r+1):
            term = F(denom*comb(r,j))
            for node,groups in ((x,tail),(y,head)):
                if node in groups:
                    sizes = groups[node].values()
                    term *= F(sum(comb(k,j) for k in sizes),comb(sum(sizes),j))
            assert term.denominator==1
            for h in range(2,j+1):
                power[h] += term.numerator*(-1)**(j-h)*comb(j,h)
    return prod(F(fac(i))**e for i,e in power.items())


def brute_null(old,rules):
    remain,tail,head,d = geometry(old,rules)
    slots = [pair for pair,n in remain.items() for _ in range(n)]
    groups = tail|head
    choices = [sorted(set(permutations(m.elements()))) for m in groups.values()]
    outcomes = Counter()
    actual = 1
    for values in product(*choices):
        take = {v:iter(a) for v,a in zip(groups,values)}
        refined = Counter((next(take[x]) if x in tail else x,
                           next(take[y]) if y in head else y) for x,y in slots)
        assert all(not list(it) for it in take.values())
        actual *= prod(fac(n) for n in refined.values())
        outcomes[tuple(sorted(refined.items()))] += 1
    assert sum(outcomes.values())==d and actual==exact_moments(remain,tail,head,d)
    for key,n in outcomes.items():
        assert check(old,rules,dict(key))[3]==n
    return d


def window(rows,n):
    out = Counter()
    for row in rows:
        s = (-1,)+tuple(row)+(-1,)
        out.update(s[i:i+n] for i in range(len(s)-n+1))
    return tuple(sorted(out.items()))


def signature(rows):
    def ok(x,y):
        return x>=0 and y>=0 and x!=y
    triples = tuple((w,n) for w,n in window(rows,3) if ok(*w[:2]) or ok(*w[1:]))
    quads = tuple((w,n) for w,n in window(rows,4)
                  if min(w)>=0 and set(w[::2]).isdisjoint(w[1::2]))
    return window(rows,2),triples,quads


def small():
    forward,backward = {},{}
    stats = Counter()
    for raw in combinations_with_replacement(product(range(2),repeat=4),2):
        rows = list(map(list,raw))
        key = signature(rows)
        old = edges(rows)
        resp = [key[0]]
        for colors in product(range(2),repeat=2):
            rules = build(old,[j for j,c in enumerate(colors) if c],2)
            nxt = edges(join(rows,rules))
            check(old,rules,nxt)
            stats['cuts'] += 1
            stats['assignments'] += brute_null(old,rules)
            resp.append(tuple(sorted(nxt.items())))
        reply = tuple(resp)
        assert forward.setdefault(key,reply)==reply
        assert backward.setdefault(reply,key)==key
        stats['banks'] += 1
    stats['classes'] = len(forward)
    def corpus(*words):
        return [list(map(int,row)) for row in words]
    a,b = corpus('0000','1001'),corpus('0001','1000')
    assert window(a,4)!=window(b,4) and signature(a)==signature(b)
    c,d = corpus('0101','0101','1100','1100'),corpus('0100','1101','0101','1100')
    assert window(c,2)==window(d,2) and window(c,3)==window(d,3)
    assert signature(c)!=signature(d)
    pairs = []
    for raw in (c,d):
        old = edges(raw)
        rules = build(old,[0],2)
        new = edges(join(raw,rules))
        pairs.append(check(old,rules,new))
    assert pairs[0][1]!=pairs[1][1]
    return dict(totals=dict(stats),interaction=pairs)


def large():
    data = open_record((ROOT/'linotype.holo').read_bytes(),PIN,KIND)
    seen,out = set(),{}
    for key,ext in [('splice-python',b'.py'),('splice-lean',b'.lean')]:
        ledger = []
        for (tag,raw),log in zip(blocks(ext,seen),data[key],strict=True):
            assert log['source']==tag
            case = {}
            for m in MODES:
                rows,start = raw,256
                old = edges(rows)
                assert read(old)[1]==log[m]['tables'][0]
                steps = []
                for i,left in enumerate(log[m]['left']):
                    rules = build(old,left,start)
                    start += len(rules)
                    rows = join(rows,rules)
                    new = edges(rows)
                    assert read(new)[1]==log[m]['tables'][i+1]
                    before,after,d,mult = check(old,rules,new)
                    steps.append(dict(bits=price(old)[0]-price(new)[0],
                                      split=round(log2(d),6),refund=round(log2(mult),6)))
                    old = new
                assert len(steps)==4
                case[m] = steps
            ledger.append(case)
        assert len(ledger)==16
        out[key] = ledger
    return out


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = monotonic()
    toy = small()
    print(toy,flush=True)
    banks = large()
    seal('linotype_law.json',pack(dict(test=toy,records=banks))+b'\n',mode=='record')
    print('512 transitions checked',monotonic()-start)


if __name__=='__main__':
    main(sys.argv[1])
