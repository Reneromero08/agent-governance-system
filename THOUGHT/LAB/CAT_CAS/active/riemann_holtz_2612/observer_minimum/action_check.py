"""Terminal differences of reversible actions on arbitrary borrowed bits.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_reversible_action
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error action_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError('require assertions')
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0,str(CORE))
import core_wall2_harness as core
S = core.S5


def gates(n,arity=2):
    return [(1<<j,sum(1<<i for i in c)) for j in range(n)
            for k in range(1,arity+1) for c in combinations([i for i in range(n) if i!=j],k)]


def direct(x,word):
    for t,c in word:
        if x&c==c:
            x ^= t
    return x


def bank(seed,d):
    return [(seed>>i)&1 for i in range(d)]


def encode(bits,x):
    for m in range(1,len(bits)+1):
        if x&m==m:
            bits[m-1] ^= 1


def push(bits,word,drop=False):
    for t,c in word:
        for m in range(1,len(bits)+1):
            if m&t and not (drop and c.bit_count()==2 and m==t):
                bits[m-1] ^= bits[((m^t)|c)-1]


def terminal(bits,n):
    return sum(bits[(1<<j)-1]<<j for j in range(n))


def echo(n,x,word,bits,fault=None):
    # Only the output accumulator is retained across the two routes.
    out = 0
    for phase in range(2):
        if phase:
            encode(bits,x)
        push(bits,word,fault=='delete')
        out ^= terminal(bits,n)
        push(bits,reversed(word),fault=='delete')
    if fault!='repair':
        encode(bits,x)
    return out


def elementary():
    total = Counter()
    for g in gates(3):
        for x,seed in product(range(8),range(64)):
            bits = bank(seed,6)
            for fault in (None,'delete','repair'):
                got = echo(3,x,[g],bits,fault)
                drift = bits!=bank(seed,6)
                err = got!=direct(x,[g])
                assert drift==(fault=='repair' and x!=0)
                assert err==(fault=='delete' and g[1].bit_count()==2 and (x&g[1])==g[1])
                if fault is None:
                    total['cases'] += 1
                total['drift'] += int(drift)
                total['bad_answers'] += int(err)
    return total


def closure(n,arity):
    # Independent Boolean truth vectors. Prepend one gate to a basis
    # at a time and stop only after a complete unchanged layer.
    basis = {}
    def add(col):
        while col:
            p = col.bit_length()-1
            if p not in basis:
                basis[p] = col
                break
            col ^= basis[p]
    for j in range(n):
        add(sum(((x>>j)&1)<<x for x in range(1<<n)))
    maps = [[direct(x,[g]) for x in range(1<<n)] for g in gates(n,arity)]
    counts = [len(basis)]
    while True:
        old = list(basis.values())
        for col in old:
            for f in maps:
                add(sum(((col>>v)&1)<<x for x,v in enumerate(f)))
        counts.append(len(basis))
        if counts[-1]==counts[-2]:
            return counts


def series():
    count = 0
    for g,h in product(gates(3),repeat=2):
        for x,seed in product(range(8),range(64)):
            d = bank(seed,6)
            assert echo(3,x,(g,h),d)==direct(x,(g,h))
            assert d==bank(seed,6)
            count += 1
    ranks = [dict(n=n,linear=closure(n,1),mixed=closure(n,2)) for n in range(3,8)]
    rng = Random(22064343)
    rows = []
    for n in range(3,9):
        d = 2**n-2
        stream = [rng.choice(gates(n)) for _ in range(128)]
        for j in range(8):
            word = stream[:1<<j]
            length = len(word)
            digest = sha256()
            toggles = 0
            for _ in range(4):
                x = rng.randrange(1<<n)
                seed = rng.getrandbits(d)
                bits = bank(seed,d)
                y = echo(n,x,word,bits)
                assert bits==bank(seed,d) and y==direct(x,word)
                # Zero initialization is a matched non-catalytic specialization.
                zero = [0]*d
                encode(zero,x)
                push(zero,word)
                assert terminal(zero,n)==y
                cut = length//2
                push(bits,word[:cut])
                push(bits,word[cut:])
                merged = bank(seed,d)
                push(merged,word)
                assert merged==bits
                push(bits,reversed(word))
                assert bits==bank(seed,d)
                toggles += 2*((1<<x.bit_count())-1-int(x==(1<<n)-1))
                digest.update(seed.to_bytes((d+7)//8,'little')+bytes([x,y]))
            rows.append(dict(n=n,length=length,bank=d,digest=digest.hexdigest(),
                             program=2*n*length,scans=4*length*d+2*d,
                             xors=4*length*(d//2),injection_xors_four=toggles,
                             dirty_total=d+5*n+length.bit_length()+6,
                             direct_total=3*n+length.bit_length()+6))
    return dict(pairs=count,ranks=ranks,rows=rows)


from candidates import cand_s5_action as alg


def cycles(perm):
    seen = [False]*240
    table = []
    for start in range(240):
        if seen[start]:
            continue
        path = []
        v = start
        while not seen[v]:
            path.append(v)
            seen[v] = True
            v = perm[v]
        assert v==start
        table.append(path)
    return table


def slots(bits,w,table,back):
    # Disjoint cycles represented by their pivot swaps.
    for r in (range(w-1,-1,-1) if back else range(w)):
        side = r&1
        for j in (range(w-1,-1,-1) if side^back else range(w)):
            for other in range(1<<(w-1)):
                low = other&((1<<j)-1)
                rest = low+((other-low)<<1)
                for path in table[side]:
                    u = path[0]
                    pivot = ((u>>1)<<w)+rest+((u&1)<<j)
                    for i in (range(len(path)-1,0,-1) if back else range(1,len(path))):
                        u = path[i]
                        target = ((u>>1)<<w)+rest+((u&1)<<j)
                        bits[pivot],bits[target] = bits[target],bits[pivot]


def full():
    rng = Random(22064345)
    table = [cycles([2*q+b for i in range(240) for q,b in [step(i>>1,i&1)]])
             for step in (S.step_lr,S.step_rl)]
    rows = []
    for w in (2,3,4):
        d = 120<<w
        digest = sha256()
        for x in range(1<<w):
            q,tape = core.oracle_balanced_s5_pingpong(bank(x,w),w)
            expected = (q<<w)+sum(b<<j for j,b in enumerate(tape))
            digest.update(expected.to_bytes(2,'little'))
            for seed in (0,(1<<d)-1,rng.getrandbits(d)):
                bits = bank(seed,d)
                out = 0
                for phase in range(2):
                    if phase:
                        bits[x] ^= 1
                    slots(bits,w,table,False)
                    for i in range(d):
                        if bits[i]:
                            out ^= i
                    slots(bits,w,table,True)
                bits[x] ^= 1
                assert out==expected and bits==bank(seed,d)
        swaps = 4*w*(1<<(w-1))*sum(240-len(table[r&1]) for r in range(w))
        rows.append(dict(w=w,bank=d,cycles=list(map(len,table)),swaps=swaps,
                         n=3<<w,digest=digest.hexdigest()))
    return rows


def lookup(x,columns):
    w = len(x)
    tape = list(x)
    q = 0
    for r in range(w):
        for j in (reversed(range(w)) if r&1 else range(w)):
            q,tape[j] = divmod(columns[r&1][2*q+tape[j]],2)
    return q,tuple(tape)


def local():
    rng = Random(22064344)
    masks,undo = alg.compile_law(S)
    columns = [[alg.observe(1<<i,m) for i in range(240)] for m in masks]
    assert all([inv[z] for z in row]==list(range(240)) for row,inv in zip(columns,undo))
    rows = []
    for small,ws in [(True,range(1,9)),(False,(8,16,32,64,128))]:
        for w in ws:
            n = (1<<w) if small else 4
            digest = sha256()
            faults = Counter()
            for i in range(n):
                x = tuple(bank(i if small else rng.getrandbits(w),w))
                correct = core.oracle_balanced_s5_pingpong(x,w)
                assert lookup(x,columns)==correct
                meter = core.SpaceMeter()
                assert core._baseline_direct_s5(x,w,S,meter)==correct
                meter.assert_balanced()
                assert meter.peak_total_bits==w+7
                digest.update(bytes([*x,correct[0],*correct[1]]))
                for seed in (0,(1<<240)-1,rng.getrandbits(240)):
                    buf = [seed]
                    meter = core.SpaceMeter()
                    assert alg.evaluate(x,w,S,meter,buf)==correct and buf==[seed]
                    meter.assert_balanced()
                    assert meter.peak_total_bits==alg.space(w,w)
                for fault in ('repair','read'):
                    buf = [seed]
                    meter = core.SpaceMeter()
                    try:
                        result = alg.evaluate(x,w,S,meter,buf,fault)
                    except ValueError as error:
                        assert str(error)=='source mismatch' and fault=='read'
                        faults['read'] += 1
                    else:
                        assert fault=='repair' and result==correct and buf!=[seed]
                        faults['repair'] += 1
                    meter.assert_balanced()
            rows.append(dict(small=small,w=w,words=n,digest=digest.hexdigest(),
                             direct=w+6*w.bit_length()+32,peak=alg.space(w,w),
                             parity_calls=16*w*w,faults=faults))
    return rows


def main():
    files = [Path(__file__),Path(core.__file__),Path(alg.__file__),HERE/'ACTION.md',
             HERE/'action_audit.py',HERE/'endpoint_audit.py',HERE/'endpoint_receipt.json']
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  elementary=elementary(),series=series(),full=full(),local=local())
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result,sort_keys=True,indent=2)+'\n'
    path = HERE/'action_receipt.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    elif sys.argv[1:] == ['--verify']:
        if data != path.read_text():
            raise ValueError('receipt mismatch')
    else:
        raise SystemExit("use --record or --verify")
    print(path.name,sha256(data.encode()).hexdigest())


if __name__ == '__main__':
    main()
