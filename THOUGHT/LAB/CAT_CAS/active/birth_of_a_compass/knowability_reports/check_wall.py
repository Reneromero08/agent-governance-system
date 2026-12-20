"""Exhaust the logical 16-state deployment space, including the unknown bit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_wall.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, build a new instrument from a preserved relation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible register model with explicit feedback assumptions
"""
from collections import Counter, defaultdict
from itertools import permutations
from check_joint import controls, calibrate, obstruction
from joint import I,build,ring
from wall import expand,direct,lift,reverse,guarded

if not __debug__:
    raise SystemExit('Assertions required')
STATES = tuple(range(16))
TARGET = tuple(i^1 if i%8<2 else i for i in STATES)


def machine(m,p):
    # Positions in the low three bits. Bit 3 belongs to the lender.
    ops = {}
    for name,move in m.items():
        ops[name] = tuple(move[i%8]+(i&8) for i in STATES)
        ops[dict(a='u',A='U',b='v',B='V')[name]] = tuple(
            move[i%8]+8 if i>=8 else i for i in STATES)
    for k in I:
        ops[str(k)] = tuple(i^8 if (i%8 if k<4 else p.index(i%8))%4==k%4 else i
                            for i in STATES)
    return ops


def effect(ops,w):
    result = STATES
    for c in w:
        result = tuple(map(ops[c].__getitem__,result))
    return result


def verify(ops,w,desired=TARGET):
    assert effect(ops,w)==desired
    assert effect(ops,reverse(w))==desired


def transpose(i,j):
    return tuple(x^i^j if x%8 in (i,j) else x for x in STATES)


def cost(w):
    return len(w),sum(c.isdigit() for c in w)


def main():
    counts,examples = Counter(),{}
    lengths = defaultdict(list)
    for seed,tail in enumerate(permutations(I[1:])):
        p = (0,)+tail
        moves = controls(p)
        ops = machine(moves,p)
        learned,_,_,_ = calibrate(moves,p)
        if learned is None:
            assert all(op[i^4]==(op[i]^4) for op in ops.values() for i in STATES)
            assert TARGET[4]!=TARGET[0]^4
            assert direct(moves['b']) is None
            assert obstruction(moves)[0]==2
            counts['locked'] += 1
            # Even here the local instrument works, but cannot cross pairs.
            verify(ops,guarded(0),transpose(0,4))
            continue
        assert learned==p
        b = ring(learned)
        simple = direct(b)
        verify(ops,simple)
        blind,_ = build(b)
        if blind:
            verify(ops,blind)
            counts['blind'] += 1
            continue
        w,proof = expand(b)
        assert (proof['order'],proof['size'])==obstruction(moves)
        assert w is not None
        verify(ops,w)
        category = 'nested' if 'child' in proof else 'first'
        if category=='first':
            assert proof['order']==4 and proof['witness'] is not None
        else:
            assert proof['order']==2 and proof['witness'] is None
            # The two kicks overlap at a single lifted endpoint.
            child = proof['child']
            u = 'u'+child+'1'+child+'U'
            assert effect(ops,u+'0')!=effect(ops,'0'+u)
            k = effect(ops,(u+'0')*2)
            assert [k[x] for x in (8,0,1)]==[0,1,8]
            assert sum(i!=j for i,j in enumerate(k))==3
            verify(ops,proof['child'],transpose(5,proof['destination']))
            assert effect(ops,lift('U'))!=TARGET
        counts[category]+=1
        examples.setdefault(category,(p,w,proof))
        for name,word in [('derived',w),('direct',simple)]:
            lengths[category,name].append(cost(word))
        for i in range(7):
            verify(ops,'A'*i+w+'a'*i,transpose(i,i+1))
        # Disable observations, leaving all motors and the borrowed bit intact.
        silent = ''.join(c for c in w if not c.isdigit())
        assert effect(ops,silent)!=TARGET
    assert sum(counts.values())==5040
    print(counts)
    for k,v in lengths.items():
        print(k,len(v),min(v),max(v),'total',sum(n for n,_ in v))
    for k,v in examples.items():
        print(k,v)


if __name__=='__main__':
    main()
