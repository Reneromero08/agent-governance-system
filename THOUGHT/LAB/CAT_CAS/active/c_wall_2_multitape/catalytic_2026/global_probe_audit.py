"""Independent tuple proof, streamed separating probes and explicit replay.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_probe
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: proof and finite falsifier audit
Research-Gate: diagnostic direct pair witnesses only
CONSTRUCTION INPUTS: input bits, candidate forecasts and public permutation laws
VERIFICATION INPUTS: two full linearized runs, exact truth and committed receipt
REPRO: python3 -B global_probe_audit.py
"""
from hashlib import sha256
from itertools import permutations,product,combinations
from pathlib import Path
import json

def need(ok):
    if not ok:
        raise ValueError('audit failed')

group = tuple(permutations(range(5)))
identity = group[0]
gens = (((1,2,3,4,0),(1,0,2,3,4)),((1,2,0,3,4),(0,2,3,4,1)))

def mul(a,b):
    return tuple(a[i] for i in b)

def flip(d,p):
    if d:
        return int((p[4]>p[3] and p[1]!=1) or p[2]==4)
    return int((p[0]>p[1] and p[2]!=2) or p[3]==0)

def translates():
    for d,pair in enumerate(gens):
        columns = {s:tuple(flip(d,mul(p,s)) for p in group) for s in group}
        need(len(set(columns.values()))==120)
        weights = []
        for s in group:
            a,b = (columns[mul(g,s)] for g in pair)
            weights.append(sum(x^y for x,y in zip(a,b)))
        need(min(weights)>0)
        print('direction',d,'nonzero contrast weights',min(weights),max(weights))

def cell(w,i):
    d,j = divmod(i,w)
    return d%2,w-j-1 if d%2 else j

def true_run(x):
    tape = list(x)
    h = identity
    reads = []
    for i in range(len(x)**2):
        d,j = cell(len(x),i)
        reads.append(tape[j])
        h = mul(h,gens[d][tape[j]])
        tape[j] ^= flip(d,h)
    return tuple(reads),tape[j]

def mismatch(x,c):
    # Public order, only one starting bit and one group element needed.
    w = len(x)
    for j,b in enumerate(x):
        h = identity
        for i,t in enumerate(c):
            d,k = cell(w,i)
            if k==j and b!=t:
                return i
            h = mul(h,gens[d][t])
            if k==j:
                b ^= flip(d,h)
    return None

def delta(d,p):
    if p is None:
        return set()
    return {mul(p,g) for g in gens[d]}

def rotate(v,g):
    return {mul(p,g) for p in v}

def observe(d,v):
    return sum(flip(d,p) for p in v)%2

def separating(w,c,start):
    # Output a stream. All later pairs are identical probes at the two
    # executions. Track only a head difference and two column differences.
    end = cell(w,w*w-1)[1]
    watched = cell(w,start)[1]
    bits = {watched:0,end:0}
    v = set()
    for i,t in enumerate(c):
        d,j = cell(w,i)
        v = rotate(v,gens[d][t])
        chosen = None
        if i>=start and j==watched:
            need(i==start or bits[j]==1)
            def result(u):
                b = bits[j]^observe(d,u)
                if i<w*(w-1):
                    return b
                out = b if j==end else bits[end]
                for k in range(i+1,w*w):
                    u = rotate(u,gens[d][c[k]])
                if j!=end:
                    out ^= observe(d,u)
                return out
            if not result(v):
                chosen = next(p for p in group if result(v^delta(d,p)))
                v ^= delta(d,chosen)
            need(result(v)==1)
        if j in bits:
            bits[j] ^= observe(d,v)
        yield (None if i==start else chosen),chosen
    need(bits[end]==1)

def run_pair(x,c,start):
    # Two complete executions for verification. The construction above
    # never reads either execution.
    w = len(x)
    vs = [{identity},{identity}]
    rows = [list(x),list(x)]
    changed = 0
    for i,(p,q) in enumerate(separating(w,c,start)):
        need((p!=q)==(i==start))
        changed += int(q is not None)
        d,j = cell(w,i)
        for r,u in enumerate((p,q)):
            vs[r] = rotate(vs[r],gens[d][c[i]])
            if rows[r][j]!=c[i]:
                vs[r] ^= delta(d,u)
            rows[r][j] ^= observe(d,vs[r])
    need(rows[0][j]!=rows[1][j] and changed<=w)
    return changed

def audit(row):
    w = row['width']
    tested = accepted = pairs = largest = 0
    for x in product(range(2),repeat=w):
        reads,truth = true_run(x)
        if w<=3:
            stream = product(range(2),repeat=w*w)
        else:
            stream = (reads,tuple(1-v for v in reads))
        for c in stream:
            tested += 1
            hit = mismatch(x,c)
            need((hit is None)==(reads==c))
            if hit is None:
                accepted += 1
            else:
                largest = max(largest,run_pair(x,c,hit))
                pairs += 1
    need(row['tested']==tested and row['accepted']==accepted)
    print('width',w,'separating pairs',pairs,'maximum nonzero positions',largest)

def forecast(m,p,a):
    x = 1
    mask = 1<<(p.bit_length()-1)
    for i in range(m):
        yield (a&x).bit_count()%2
        x <<= 1
        if x&mask:
            x ^= p

def cover(m,k):
    d = k+m.bit_length()
    # Find all independent projections by streaming the basis seeds.
    # The set of missing requests is verification-only.
    missing = set(combinations(range(m),k))
    for low in range(1<<d):
        if not missing:
            break
        p = (1<<d)|low
        rows = [tuple(forecast(m,p,1<<j)) for j in range(d)]
        for positions in tuple(missing):
            span = {0}
            for row in rows:
                v = sum(row[i]<<j for j,i in enumerate(positions))
                span |= {s^v for s in span}
            if len(span)==1<<k:
                missing.remove(positions)
    need(not missing)
    print('subcube coverage',m,k,'fixed label requests',
          len(tuple(combinations(range(m),k)))*(1<<k))

def challenge():
    # For each event and each mask bit compare both orientations.
    # At a single multiply the independence test forces the predictor.
    for b,u,swap,c in product((0,1),repeat=4):
        x,y = (b,b^u) if not swap else (b^u,b)
        images = {(c&y)^((x^c)&t) for t in (0,1)}
        need((len(images)==1)==(c==x))
        need((b&(b^u)) in images)
        if len(images)==1:
            need((c^(swap&u))==b)
    print('challenge taps and both orientations passed')

if __name__=='__main__':
    here = Path(__file__).resolve().parent
    record = json.loads((here/'global_probe.json').read_text())
    need(record['source']['global_probe.py']==sha256((here/'global_probe.py').read_bytes()).hexdigest())
    translates()
    for item in record['core']:
        audit(item)
    for k in range(4):
        cover(9,k)
    challenge()
