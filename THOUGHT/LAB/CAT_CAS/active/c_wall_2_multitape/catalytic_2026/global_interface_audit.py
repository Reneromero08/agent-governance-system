"""Independent projections, interior support components and S5 cycle types.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_interface
CORE_TARGET: general multitape and balanced S5
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: finite mathematical controls
Research-Gate: diagnostic verification of finite identities only
CONSTRUCTION INPUTS: alphabet size, laws and input length
VERIFICATION INPUTS: path search, tuple permutations and committed receipt
REPRO: python3 -B global_interface_audit.py
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations,permutations,product
from pathlib import Path
import json

def need(ok):
    if not ok:
        raise ValueError('audit mismatch')

def balls():
    # Two center states, each with two different families of deviations.
    b = 2
    size = 16*b
    masks = [sum(1<<i for i in subset) for j in range(b+1)
             for subset in combinations(range(size),j)]
    centers = [0,(1<<size)-1]
    sets = {}
    used = set(centers)
    for j,(t,q) in enumerate(product((0,1),(2,3))):
        v = ((1<<(4*b))-1)<<(j*4*b)
        ball = {v^m for m in masks}
        need(not (ball&used))
        used.update(ball)
        sets[t,q] = (v,ball)
    data = {}
    fill = 0
    for (t,q),(v,ball) in sets.items():
        target = 1
        while target<len(ball)+1:
            target *= q
        symbols = set(ball)|{centers[t]}
        while len(symbols)<target:
            if fill not in used:
                used.add(fill)
                symbols.add(fill)
            fill += 1
        data[t,q] = symbols
        # Rank of all degree <=2 physical monomials evaluated on the ball.
        # Use literal bits in the original basis (no offset).
        for p in (2,3):
            pivots = {}
            for x in sorted(ball):
                row = {j:1 for j,m in enumerate(masks) if x&m==m}
                while row:
                    i = max(row)
                    if i not in pivots:
                        inv = pow(row[i],-1,p)
                        pivots[i] = {j:a*inv%p for j,a in row.items()}
                        break
                    c = row[i]
                    for j,a in pivots[i].items():
                        u = (row.get(j,0)-c*a)%p
                        if u:
                            row[j] = u
                        else:
                            row.pop(j,None)
            need(len(pivots)==len(masks))
    for i,j in combinations(data,2):
        expect = {centers[i[0]]} if i[0]==j[0] else set()
        need(data[i]&data[j]==expect)
    print('balls',len(masks),'rank checked over 2 and 3, sizes',list(map(len,data.values())))

def paths(q,n,h,k,identity):
    # Exact support graph on n(h+1) sites. All pairs of connected
    # low-weight endpoints must agree past the last differing layer.
    length = n*(h+1)
    unit = [q**i for i in range(length)]
    laws = []
    for i in range(length):
        sign = [(i,1)]
        if i>=n:
            sign.extend([(i-i%n-n+(i+j)%n,-1) for j in range(1 if identity else 3)])
        laws.append(sign)
    words = {}
    for count in range(k+1):
        for support in combinations(range(length),count):
            for vals in product(range(1,q),repeat=count):
                words[sum(a*unit[j] for j,a in zip(support,vals))] = count
    total = len(words)
    components = 0
    deep = [-1,-1]
    while words:
        components += 1
        stack = [words.popitem()]
        first = [None,None]
        while stack:
            x,w = stack.pop()
            for b in range(1,3):
                if w>b:
                    continue
                if first[b-1] is None:
                    first[b-1] = x
                u = first[b-1]
                for t in reversed(range(h+1)):
                    if x//unit[t*n]!=u//unit[t*n]:
                        deep[b-1] = max(deep[b-1],t)
                        break
            for row in laws:
                for m in range(1,q):
                    y = x
                    for j,d in row:
                        old = x//unit[j]%q
                        y += ((old+d*m)%q-old)*unit[j]
                    if y in words:
                        stack.append((y,words.pop(y)))
    print('paths',q,n,h,k,identity,total,components,deep)
    return deep

def cycles(receipt):
    group = list(permutations(range(5)))
    def law(reverse):
        images = []
        for p,a in product(group,(0,1)):
            if reverse:
                g = [(1,2,0,3,4),(0,2,3,4,1)][a]
                r = tuple(p[j] for j in g)
                bit = (r[4]>r[3] and r[1]!=1) or r[2]==4
            else:
                g = [(1,2,3,4,0),(1,0,2,3,4)][a]
                r = tuple(p[j] for j in g)
                bit = (r[0]>r[1] and r[2]!=2) or r[3]==0
            images.append(2*group.index(r)+(a^bit))
        return images
    f,g = law(False),law(True)
    relative = dict(zip(g,f))
    for perm,(k,count) in zip([f,g,relative],receipt['s5']['first_fixed_count_failures']):
        left = set(range(240))
        c = Counter()
        while left:
            a = start = min(left)
            length = 0
            while a in left:
                left.remove(a)
                length += 1
                a = perm[a]
            need(a==start)
            c[length] += 1
        need(sum(i*c[i] for i in c if k%i==0)==count and 240%count)
        print('cycles',dict(sorted(c.items())))
    # At the first reversal, all 240 pairs actually occur.
    reached = set()
    for x in product((0,1),repeat=14):
        a = 0
        for t in x:
            out = f[2*a+t]
            a = out//2
        reached.add(out)
    need(len(reached)==240)
    print('first right-to-left inputs',len(reached))

def digit_weight(h,j,p):
    w = 1
    while h or j:
        a,b = h%p,j%p
        if b>a:
            return 0
        if a==2 and b==1:
            w = w*2%p
        h,j = h//p,j//p
    return w

def scalar_direct(x,y):
    n = len(x)
    outer = 0
    for i in range(n):
        inner = 0
        for j in range(i,n):
            inner ^= digit_weight(n-1,j-i,2)*x[j]
        outer = (outer+digit_weight(n-1,i,3)*(inner+y[i]))%3
    return (6,3,1)[outer]

def raw_label_iteration(x,y):
    # Literal table restriction to the reachable labels, in physical order.
    binary = {(0,0):0,(0,4):4,(4,0):4,(4,4):0}
    link = {0:(6,3,1),4:(3,1,6)}
    ternary = {6:{6:6,3:3,1:1},3:{6:3,3:1,1:6},1:{6:1,3:6,1:3}}
    row = [4*v for v in x]
    for _ in range(len(x)-1):
        for i in range(len(x)-1):
            row[i] = binary[row[i],row[i+1]]
    row = [link[t][v] for t,v in zip(row,y)]
    for _ in range(len(x)-1):
        for i in range(len(x)-1):
            row[i] = ternary[row[i]][row[i+1]]
    return row[0]

def independent_counts(receipt):
    # In the chosen coordinates, powers of I+shift are Pascal rows.
    from math import comb
    for trial in receipt['transfer']:
        n = trial['n']
        c = Counter()
        for x in product(range(2),repeat=n):
            u = [sum(comb(n-1,j-i)*x[j] for j in range(i,n))%2 for i in range(n)]
            for y in product(range(3),repeat=n):
                a = sum(comb(n-1,i)*(u[i]+y[i]) for i in range(n))%3
                need(scalar_direct(x,y)==(6,3,1)[a]==raw_label_iteration(x,y))
                c[str((6,3,1)[a])] += 1
        need(dict(c)==trial['answers'] and sum(c.values())*2==trial['seeded'])
    print('Pascal counts and per-input digit baseline reproduced')

if __name__=='__main__':
    here = Path(__file__).resolve().parent
    cert = json.loads((here/'global_interface.json').read_text())
    need(sha256((here/'global_interface.py').read_bytes()).hexdigest()==cert['source']['global_interface.py'])
    independent_counts(cert)
    cycles(cert)
    balls()
    for q in (2,3):
        need(paths(q,4,6,3,False)==[2,6])
        need(paths(q,4,6,3,True)==[6,6])
