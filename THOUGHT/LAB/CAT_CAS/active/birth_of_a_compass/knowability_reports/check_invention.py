"""Independent exact scoring by reachable partitions, with ordered I/O replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_invention.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a two-query instrument from anonymous row utilities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite decision theory, external clock and atomic queries
"""
from collections import Counter
from itertools import combinations, product
from random import Random
from instrument import calibrate, invent, deploy

if not __debug__:
    raise SystemExit('Run with assertions')


def scores(rows):
    # Direct best action for each joint (retained bit, late reply) cell.
    return [sum(max(sum(row[y][t] for i,row in enumerate(rows)
                        if (m>>i)&1==b) for t in (0,1))
                for y in range(len(rows[0])) for b in (0,1))
            for m in range(1<<len(rows))]


def reference(values,cols):
    full = len(values)-1
    adaptive = fixed = 0
    for c in cols:
        # Each branch stores 0, 1, its second reply or that reply negated.
        choices = [{0,side}|{v&side for q in cols for v in (q,full^q)}
                   for side in (c,full^c)]
        adaptive = max(adaptive,max(values[a|b] for a in choices[0] for b in choices[1]))
        for q in cols:
            cells = [a&b for a in (c,full^c) for b in (q,full^q)]
            # Complement-equivalent encoders have equal scores.
            masks = [0]
            for block in cells[:3]:
                masks += [m|block for m in masks]
            fixed = max(fixed,max(values[m] for m in masks))
    return adaptive,max(values),fixed


def replay(rows,cols,program):
    total = 0
    for i,row in enumerate(rows):
        for y,pay in enumerate(row):
            trace = []
            def probe(j):
                assert 0<=j<len(cols) and len(trace)<2
                trace.append(j)
                return (cols[j]>>i)&1
            def late():
                assert len(trace)==2
                trace.append(None)
                return y
            total += pay[deploy(program,probe,late)]
            assert len(trace)==3
    return total


def fixture():
    rng = Random(1049)
    handles = list(product((0,1),repeat=3))
    rng.shuffle(handles)
    symbols = list(product((1,2,3),(0,1)))
    rng.shuffle(symbols)
    rows = [[[0,0] for _ in symbols] for _ in handles]
    for x in product((0,1),repeat=4):
        h = tuple(x[0]^a for a in x[1:])
        for j in range(1,4):
            rows[handles.index(h)][symbols.index((j,x[j]))][x[0]] += 1
    pairs = list(combinations(range(4),2))
    rng.shuffle(pairs)
    cols = []
    for a,b in pairs:
        flip = rng.randrange(2)
        cols.append(sum(((h[a]^h[b]^flip)<<i)
                        for i,h in enumerate((0,)+r for r in handles)))
    return rows,cols,pairs,handles


def checker(rows):
    values = scores(rows)
    model = calibrate(rows)
    reverse = calibrate(rows[::-1])
    width = len(rows)
    def check(cols):
        pred = invent(model,cols)
        expected = reference(values,cols)
        assert pred[:3]==expected, (cols,pred,expected)
        assert replay(rows,cols,pred[3])==pred[0]
        swapped = [int(format(((1<<width)-1)^v,'0%db'%width)[::-1],2)
                   for v in cols[::-1]]
        alt = invent(reverse,swapped)
        assert alt[:3]==expected
        assert replay(rows[::-1],swapped,alt[3])==alt[0]
        return pred
    return check


def main():
    rows,cols,pairs,handles = fixture()
    check = checker(rows)
    menus = Counter(check(menu)[:3] for k in range(1,7) for menu in combinations(cols,k))
    # Independent post-proof diagnostic, never used by the compiler.
    for k in range(1,7):
        for ids in combinations(range(6),k):
            available = {pairs[i] for i in ids}
            stars = {b for a,b in available if a==0}
            feasible = any(a and ({a,b} & stars) and ({1,2,3}-{a,b})<=stars
                           for a,b in available)
            expected = 36 if feasible else (32 if stars else 24)
            assert check([cols[i] for i in ids])[0]==expected
    print('Physical menus (adaptive, ceiling, fixed)',sorted(menus.items()))
    result = check(cols)
    assert result[:3]==(36,36,32)
    root,arms,decoder = result[3]
    print('Ports 0..3 are 2,3,5,7. Root',pairs[root],
          'branches',[(pairs[j],rule) for j,rule in arms])
    star = [v for v,p in zip(cols,pairs) if 0 in p]
    impossible = check(star)
    print('Raw emitted program',result[3], 'anonymous columns',cols)
    print('Star only',impossible[:3])
    assert impossible[0]<impossible[1]
    # Same unordered distribution, opposite handle pairing, no retraining.
    broken = [rows[handles.index(tuple(1-v for v in h))] for h in handles]
    wrong = replay(broken,cols,result[3])
    assert wrong+result[0]==48
    print('Broken pairing',wrong)
    cuts = [m for m in range(128) if m.bit_count()==4]
    counts = Counter(check(menu)[:3] for menu in combinations(cuts,3))
    assert sum(counts.values())==6545
    print('Balanced triples',sorted(counts.items()))
    asym = Counter()
    for seed in range(910000,910032):
        rng = Random(seed)
        pay = [[[rng.randrange(6) for _ in range(2)] for _ in range(4)] for _ in range(7)]
        best,ceiling,fixed,_ = checker(pay)([rng.randrange(128) for _ in range(5)])
        asym[best==ceiling,best>fixed] += 1
    print('Asymmetric (ceiling reached, routing useful)',sorted(asym.items()))


if __name__=='__main__':
    main()
