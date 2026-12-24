"""Finite hidden-alphabet discovery, conversion and full unary consequences.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_interface
CORE_TARGET: general deterministic multitape and balanced S5
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: proof audit and explicit constructive escape
Research-Gate: diagnostic finite examples only, no performance claim
CONSTRUCTION INPUTS: raw label tables, width, read-only labels, one arbitrary bit
VERIFICATION INPUTS: projected codes, direct iteration, oracle and initial bit snapshots
REPRO: python3 -B global_interface.py --check
"""
from hashlib import sha256
from pathlib import Path
from itertools import product, permutations
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0,str(CORE))
from core_wall2_harness import S5,oracle_balanced_s5_pingpong

def need(ok):
    if not ok:
        raise ValueError('interface check failed')

# Fixture generation. The solver receives only the raw tables.
codes = {2:((0,7),(4,3)),3:((0,1,6),(4,2,5))}
third = (6,3,1)

def fixtures():
    first = {}
    for q,words in codes.items():
        for t,row in enumerate(words):
            for j in range(3):
                need({x>>j&1 for x in row}=={0,1})
            for u,line in enumerate(words):
                for i,x in enumerate(row):
                    for j,y in enumerate(line):
                        z = words[t^u][(i+j)%q]
                        need(first.setdefault((x,y),z)==z)
    second,link = {},{}
    for x,y in product(range(8),repeat=2):
        default = (5*x+3*y+1)%8
        first.setdefault((x,y),default)
        second[x,y] = (third[(third.index(x)+third.index(y))%3]
                       if x in third and y in third else default)
        link[x,y] = third[((x>>2)+y)%3]
    return first,second,link

def discover(table,required):
    # All injections of every possible prime alphabet into eight labels.
    # Nothing about the arithmetic, hidden set or ordering is given.
    for q in (2,3,5,7):
        for code in permutations(range(8),q):
            if not required.issubset(code):
                continue
            if any(table[a,b] not in code for a in code for b in code):
                continue
            def f(i,j):
                return code.index(table[code[i],code[j]])
            c = f(0,0)
            a,b = (f(1,0)-c)%q,(f(0,1)-c)%q
            if all(f(i,j)==(a*i+b*j+c)%q for i in range(q) for j in range(q)):
                return code,(a,b,c)
    return None

def power(q,abc,n,i,j,h):
    # Index n is the homogeneous coordinate. The final ordinary wire copies.
    if h==1:
        if i>=n-1:
            return int(i==j)
        a,b,c = abc
        return a if i==j else b if i+1==j else c if j==n else 0
    v = 0
    for k in range(n+1):
        u = power(q,abc,n,i,k,h//2)
        v += u*power(q,abc,n,k,j,h-h//2)
        v %= q
    return v

def evaluate(tables,x,y,z,borrow):
    first,second,link = tables
    n = len(x)
    c1,p1 = discover(first,set(x))
    c2,p2 = discover(second,{link[w,a] for w in c1 for a in y})
    def inner(i,z):
        q = len(c1)
        out = power(q,p1,n,i,n,n-1)
        for j in range(n):
            u = power(q,p1,n,i,j,n-1)
            a = c1.index(x[j])
            if borrow:
                out = (out-u*z)%q
                z ^= a&1
                out = (out+u*z)%q
                z ^= a&1
                out = (out+u*(a-(a&1)+2*(z&a&1)))%q
            else:
                out = (out+u*a)%q
        return c1[out],z
    q = len(c2)
    out = power(q,p2,n,0,n,n-1)
    for j in range(n):
        u = power(q,p2,n,0,j,n-1)
        a,z = inner(j,z)
        out = (out+u*c2.index(link[a,y[j]]))%q
    return c2[out],z,len(c1),len(c2)

def direct(tables,x,y):
    first,second,link = tables
    def apply(f,r):
        for _ in range(len(r)-1):
            r = tuple(f[a,b] for a,b in zip(r,r[1:]))+(r[-1],)
        return r
    u = apply(first,x)
    v = tuple(link[a,b] for a,b in zip(u,y))
    return apply(second,v)[0]

def transfer(n,tables):
    count = broken = change = 0
    results = {}
    fields = set()
    for x,y in product(product((0,4),repeat=n),product(range(3),repeat=n)):
        val = direct(tables,x,y)
        change += val!=direct(tables,(4-x[0],)+x[1:],y)
        results[val] = results.get(val,0)+1
        for z in (0,1):
            clean = evaluate(tables,x,y,z,False)
            dirty = evaluate(tables,x,y,z,True)
            need(clean==dirty and dirty[:2]==(val,z))
            fields.add(dirty[2:])
            broken += int((dirty[1]&0)!=z)
            count += 1
    need(change*2==count and broken*2==count)
    return dict(n=n,seeded=count,erased=broken,changed=change,answers=results,fields=sorted(fields))

def kernel(rows,p):
    # Nullspace basis of the local truth evaluation matrix.
    a = [list(row) for row in rows]
    rank = 0
    cols = len(a[0])
    pivots = []
    for j in range(cols):
        for k in range(rank,len(a)):
            if a[k][j]%p:
                break
        else:
            continue
        s = pow(a[k][j],-1,p)
        a[k],a[rank] = a[rank],[v*s%p for v in a[k]]
        for i in range(len(a)):
            if a[i][j] and i!=rank:
                a[i] = [(u-v*a[i][j])%p for u,v in zip(a[i],a[rank])]
        pivots.append(j)
        rank += 1
    out = []
    for j in range(cols):
        if j in pivots:
            continue
        b = [0]*cols
        b[j] = 1
        for i,k in enumerate(pivots):
            b[k] = -a[i][j]%p
        out.append(b)
    return out

def unary(table,p):
    def bits(x):
        return tuple(x>>j&1 for j in range(3))
    rows = [(1,)+bits(a)+bits(b)+bits(table[a,b]) for a,b in product(range(8),repeat=2)]
    laws = kernel(rows,p)
    forced = []
    for a,b in product((0,4),repeat=2):
        sysrows = laws.copy()
        for i,c in enumerate(bits(a)+bits(b)):
            sysrows.append([-c%p]+[int(j==i) for j in range(9)])
        null = kernel(sysrows,p)
        ans = bits(table[a,b])
        hits = [j for j in range(3) if all((v[j+7]-ans[j]*v[0])%p==0 for v in null)]
        need(not hits)
        forced.append(len(hits))
    return dict(p=p,laws=len(laws),forced=forced)

def s5():
    v = list(range(240))
    a,b = [[2*q+t for i in v for q,t in [fn(*divmod(i,2))]]
           for fn in (S5.step_lr,S5.step_rl)]
    out = []
    for perm in (a,b,[a[b.index(i)] for i in v]):
        need(sorted(perm)==v)
        cur = v
        for k in range(1,241):
            cur = [perm[i] for i in cur]
            count = sum(i==j for i,j in enumerate(cur))
            if count and 240%count:
                out.append([k,count])
                break
    need(len(out)==3)
    # The first sweep reaches all heads before visiting position 14.
    heads = {S5.id_elem}
    for _ in range(13):
        heads = {S5.step_lr(q,t)[0] for q in heads for t in (0,1)}
    need(len(heads)==120)
    totals = 0
    for w in range(1,7):
        for x in product(range(2),repeat=w):
            tape = list(x)
            q = S5.id_elem
            for r in range(w):
                for i in (reversed(range(w)) if r%2 else range(w)):
                    q,tape[i] = divmod((b if r%2 else a)[2*q+tape[i]],2)
            need((q,tuple(tape))==oracle_balanced_s5_pingpong(x,w))
            totals += 1
    return dict(first_fixed_count_failures=out,heads=len(heads),full_runs=totals)

def run():
    tables = fixtures()
    wrong = tables[0].copy()
    wrong[4,4] = 4
    need(discover(wrong,{0,4}) is None)
    open_table = tables[0].copy()
    open_table[0,4] = 1
    need(discover(open_table,{0,4}) is None)
    return dict(source={f.name:sha256(f.read_bytes()).hexdigest() for f in
                 (Path(__file__),CORE/'core_wall2_harness.py')},
                unary=[unary(tables[0],p) for p in (2,3)],
                transfer=[transfer(n,tables) for n in (2,3,4)],s5=s5())

if __name__=='__main__':
    need(sys.argv[1:] in (['--preview'],['--record'],['--check']))
    text = json.dumps(run(),sort_keys=True,indent=2)+'\n'
    path = HERE/'global_interface.json'
    if '--record' in sys.argv:
        with path.open('x') as f:
            f.write(text)
    if '--check' in sys.argv:
        need(path.read_text()==text)
    print(text)
