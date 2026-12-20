"""Corollary after the main test: learn from a forbidden fourth choice.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer_wall.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, build a new instrument from a preserved relation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible register model with explicit feedback assumptions
"""
from itertools import permutations
from collections import Counter
from joint import I, A, ring
from wall import relation, expand, reverse
from check_joint import controls
from check_wall import machine, transpose, verify, effect


def lessons(b):
    # Verification only. Hidden demonstrations range over the entire blind group.
    queue = [I]
    seen = {I}
    for g in queue:
        for motor in (A,b):
            child = tuple(motor[i] for i in g)
            if child not in seen:
                queue.append(child)
                seen.add(child)
    return queue


def identify(call,b):
    # A phase reading, plus a calibrated excursion when the two lifts disagree.
    # Return the demonstration output to its initial location after reading it.
    table = {}
    for i in range(3):
        a = call(i,0)
        lo,hi = a,a+4
        k = 0
        while lo%4==hi%4:
            lo,hi = b[lo],b[hi]
            k += 1
            assert k<8
        reply = call(i,k)
        assert reply in (lo%4,hi%4)
        table[i] = a if reply==lo%4 else a+4
    return table


def infer(f,observed):
    out = dict(observed)
    while len(out)<8:
        n = len(out)
        for t in permutations(sorted(out),3):
            i = f[t]
            if i not in out:
                out[i] = f[tuple(out[j] for j in t)]
        assert len(out)>n
    return tuple(out[i] for i in I)


def command(word,i,j):
    # Move i toward j, apply one adjacent exchange, undo the approach.
    i,j = sorted((i,j))
    def edge(k):
        return 'A'*k+word+'a'*k
    approach = ''.join(edge(k) for k in range(i,j-1))
    return approach+edge(j-1)+reverse(approach)


def test():
    # Identify the family independently using the previous study's orbit size.
    # An orbit of 0,1,2,3 with 336 elements and every triple is decisive.
    from check_joint import obstruction
    from joint import build
    calls = Counter()
    total = families = 0
    for tail in permutations(I[1:]):
        p = (0,)+tail
        b = ring(p)
        if build(b)[0] is not None or obstruction(controls(p))!=(4,336):
            continue
        families += 1
        f = {t[:3]:t[-1] for t in relation(b)}
        assert len(f)==336
        macro,_ = expand(b)
        ops = machine(controls(p),p)
        # Check all 28 possible physical programs once per wiring.
        recipes = {}
        for i in I:
            for j in range(i+1,8):
                plan = command(macro,i,j)
                verify(ops,plan,transpose(i,j))
                recipes[i,j] = plan
        group = lessons(b)
        lookup = {g[:3]:g for g in group}
        assert len(group)==len(lookup)==336
        # Change only unobserved outputs. The hidden action breaks the
        # learned relation but leaves the teaching transcript identical.
        outsider = (0,1,2,3,4,6,5,7)
        guess = infer(f,dict(enumerate(outsider[:3])))
        assert guess==I and outsider not in group
        assert tuple(sorted(guess[6:]))!=tuple(sorted(outsider[6:]))
        assert len({g[6] for g in group if g[:2]==(0,1)})==6
        for hidden in group:
            prepared = {}
            def observe(i,k):
                if k==0:
                    assert i not in prepared
                    prepared[i] = hidden[i]
                start = prepared[i]
                x = start
                for _ in range(k):
                    x = b[x]
                answer = x%4
                for _ in range(k):
                    x = b.index(x)
                assert x==start
                calls[k] += 1
                return answer
            taught = identify(observe,b)
            assert set(prepared)=={0,1,2}
            restored = infer(f,taught)
            plan = recipes[tuple(sorted(restored[6:]))]
            assert restored==hidden==lookup[hidden[:3]]
            assert effect(ops,plan)==transpose(hidden[6],hidden[7])
            total += 1
    print('worlds',families,'new actions',total,'probe distances',calls)
    assert families==160 and total==53760


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use assertions')
    test()
