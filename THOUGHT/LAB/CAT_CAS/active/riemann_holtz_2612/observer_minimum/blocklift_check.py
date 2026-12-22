"""Exact space bills and polynomial extensions of adaptive and S5 blocks.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: recursive_block_extension
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error blocklift_check.py --verify
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import isqrt
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError("require assertions")
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0,str(CORE))
import core_wall2_harness as core
from candidates import cand_s5_regen as cursor
S = core.S5
P = 257


def bills():
    rows = []
    for k in range(6,37):
        for a2,c2 in product((1,2),(0,1)):
            opts = []
            for j in range(k+1):
                local = 1+isqrt((1<<(a2*j))-1)
                stack = (1<<(k-j))*(1+isqrt((1<<(c2*j))-1))
                opts.append((local,stack))
            separate = min(max(pair) for pair in opts)
            together = min(sum(pair) for pair in opts)
            assert separate <= together <= 2*separate
            if a2==2:
                assert separate**2>=1<<k
            rows.append([k,a2,c2,separate,together])
    return rows


def xor_depth():
    # Diagonal restriction of the actual polynomial, no degree reduction.
    u = v = [0,1]
    rows = []
    for i in range(1,16):
        dest = [0]*(len(u)+len(v)-1)
        for a,x in enumerate(u):
            dest[a] += x
            for b,y in enumerate(v):
                dest[a+b] -= 2*x*y
        for b,y in enumerate(v):
            dest[b] += y
        u,v = v,[x%P for x in dest]
        assert v[-1]
        for x,y in product((0,1),repeat=2):
            r,s = x,y
            for _ in range(i):
                r,s = s,(r+s-2*r*s)%P
            assert (r,s)==[(x,y),(y,x^y),(x^y,x)][i%3]
        rows.append([i,len(u)-1,len(v)-1,v[-1],(1,2,2)[i%3]])
    return rows


def weight(z,b):
    return z if b else (1-z)%P


def next_query(a):
    if a==0:
        return 0,1,2
    if a<=2:
        return a,2*a+1,2*a+2
    i,v = divmod(a-3,2)
    return (0,9,7+v) if i else (0,7+v,9)


def mid(z,a,b,q,cost,depth=0):
    cost['calls'] += 1
    cost['depth'] = max(cost['depth'],depth)
    if q==1:
        if a>=7:
            return int(a==b)
        j,u,v = next_query(a)
        cost['point_reads'] += 1
        return ((u==b)*(1-z[j])+(v==b)*z[j])%P
    total = 0
    for m in range(10):
        left = mid(z,a,m,q//2,cost,depth+1)
        right = mid(z,m,b,q-q//2,cost,depth+1)
        total = (total+left*right)%P
        cost['products'] += 1
    return total


def adaptive():
    counts = Counter()
    cost = Counter()
    digest = sha256()
    for z in product(range(4),repeat=3):
        canon = 0
        paths = [0,0,0]
        for x,y,t in product((0,1),repeat=3):
            canon += (t if x else y)*weight(z[0],x)*weight(z[1],y)*weight(z[2],t)
            paths[y if t==x else 2] += weight(z[0],x)*weight(z[x+1],y)*weight(z[0],t)
        got = [mid(z,0,b,3,cost) for b in (7,8,9)]
        assert got==[p%P for p in paths] and sum(got)%P==1
        counts['points'] += 1
        counts['nonzero_trap'] += int(got[2]!=0)
        counts['differs'] += int(got[1] != canon%P)
        if max(z)<=1:
            assert got[1]==z[1+z[0]] and got[2]==0
            counts['boolean'] += 1
        digest.update(bytes(z))
        for n in got:
            digest.update(n.to_bytes(2,'little'))
    assert counts['differs'] and counts['nonzero_trap']
    return dict(counts=counts,cost=cost,digest=digest.hexdigest())


def projection(q,y):
    return tuple((q>>j)&1 for j in range(7))+(y,)


def transfer(z,fault=False):
    # Sparse evaluation of two successive weighted scans. No read tape.
    inv = (S.mul[S.gL0].index(0),S.mul[S.gL1].index(0))
    a = {0:1}
    work = 0
    for p in z:
        new = defaultdict(int)
        for q,m in a.items():
            for b in (0,1):
                v = m*weight(p,b)%P
                if v:
                    new[S.step_lr(q,b)[0]] += v
                    work += 1
        a = new
    r = {(q,q):m%P for q,m in a.items()}
    peak = len(r)
    out = [0]*8
    trap = 0
    for i in range(len(z)-1,-1,-1):
        p = z[i]
        new = defaultdict(int)
        for (q,h),m in r.items():
            for b in (0,1):
                v = m*weight(p,b)%P
                if not v:
                    continue
                work += 1
                old = S.mul[q][(S.gL0,S.gL1)[b] if fault else inv[b]]
                g,y = S.step_rl(h,b^S.nlL[q])
                if i:
                    new[old,g] += v
                elif old:
                    trap += v
                else:
                    for j,bit in enumerate(projection(g,y)):
                        out[j] += bit*v
        r = new
        peak = max(peak,len(r))
    return tuple(t%P for t in out),trap%P,work,peak


def product_weight(z,x):
    m = 1
    for p,b in zip(z,x,strict=True):
        m = m*weight(p,b)%P
    return m


def enumerate_paths(z):
    words = list(product((0,1),repeat=len(z)))
    masses = {x:product_weight(z,x) for x in words}
    out = [0]*8
    canon = [0]*8
    trap = 0
    accepted = 0
    tab = cursor.setup(S)
    for x in words:
        a,tape = core.oracle_balanced_s5_pingpong(x,2)
        for j,bit in enumerate(projection(a,tape[0])):
            canon[j] += masses[x]*bit
        last,_ = core.oracle_balanced_s5_pingpong(x,1)
        for u in words:
            q = g = last
            v = masses[x]*masses[u]%P
            for b in reversed(u):
                q,y = cursor.move(tab,0,False,q,b)
                g,y = cursor.move(tab,1,True,g,y)
            if q:
                trap += v
            else:
                accepted += v
                for j,bit in enumerate(projection(g,y)):
                    out[j] += bit*v
    assert (trap+accepted)%P==1
    return tuple(t%P for t in out),trap%P,tuple(t%P for t in canon)


def pairs(rng):
    rows = []
    for w in range(1,7):
        points = list(product((0,1),repeat=w))
        points += [tuple(rng.randrange(2,P) for _ in range(w)) for _ in range(4)]
        metrics = Counter()
        digest = sha256()
        for z in points:
            got,trap,work,peak = transfer(z)
            expected,bad,canon = enumerate_paths(z)
            assert (got,trap)==(expected,bad)
            broken = transfer(z,True)
            if max(z)<=1:
                assert got==canon and trap==0
                metrics['boolean'] += 1
                metrics['inverse_fail'] += int(broken[:2]!=(got,trap))
            else:
                metrics['off_cube'] += 1
                metrics['different'] += int(got!=canon)
                metrics['lost_mass_if_omitted'] += int(trap!=0)
            metrics['edges'] += work
            metrics['max_entries'] = max(metrics['max_entries'],peak)
            for n in (*z,*got,trap,*canon):
                digest.update(n.to_bytes(2,'little'))
        rows.append(dict(w=w,metrics=metrics,digest=digest.hexdigest()))
    return rows


def scale(rng):
    rows = []
    for w in (8,16,32,64,128):
        digest = sha256()
        for _ in range(4):
            value = rng.getrandbits(w)
            x = tuple(value>>i&1 for i in range(w))
            q,y = core.oracle_balanced_s5_pingpong(x,2)
            assert transfer(x)==(projection(q,y[0]),0,2*w,1)
            full = core.oracle_balanced_s5_pingpong(x,w)
            counts = Counter()
            def event(key,*args):
                counts[key] += 1
            meter = core.SpaceMeter()
            assert cursor.evaluate(x,w,S,meter,audit=event)==full
            meter.assert_balanced()
            direct = core.SpaceMeter()
            assert core._baseline_direct_s5(x,w,S,direct)==full
            direct.assert_balanced()
            assert counts['scan']==w+1 and counts['cell']==w*(w*(w+1)//2+w)
            assert meter.peak_total_bits==7*w+6*w.bit_length()+68
            assert direct.peak_total_bits==w+7
            digest.update(bytes([*x,q,*y,full[0],*full[1]]))
        rows.append(dict(w=w,digest=digest.hexdigest(),queries=w*counts['scan'],
                         cells=counts['cell'],cursor=meter.peak_total_bits,
                         direct=w+6*w.bit_length()+32,bare=direct.peak_total_bits))
    return rows


def main():
    files = [Path(__file__),Path(core.__file__),Path(cursor.__file__),HERE/'BLOCKLIFT.md',
             HERE/'blocklift_audit.py',HERE/'endpoint_audit.py',HERE/'endpoint_receipt.json']
    rng = Random(22060014)
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  bills=bills(),xor=xor_depth(),adaptive=adaptive(),
                  pairs=pairs(rng),scale=scale(rng))
    harness = core.evaluate_balanced_s5_solver(cursor.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result,sort_keys=True,indent=2)+'\n'
    path = HERE/'blocklift_receipt.json'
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
