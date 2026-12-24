"""Exhaust character paths and return an actual mixed-characteristic answer.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_promotion
CORE_TARGET: deterministic multitape and balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: finite witnesses and direct exact escape
Research-Gate: diagnostic proof tests only, no resource promotion
CONSTRUCTION INPUTS: size, public columns, base strings, one dirty bit
VERIFICATION INPUTS: path components, restored bit and direct answers
REPRO: python3 -B global_promotion.py --check
"""
from itertools import combinations, product
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0,str(CORE))
from core_wall2_harness import S5

def need(ok):
    if not ok:
        raise ValueError('proof obligation failed')

def graph(q,n,h,identity=False):
    # Build all components incrementally in support order. Values are
    # translated by the true solution, so each row has RHS zero.
    count = n*(h+1)
    powers = [q**i for i in range(count)]
    rows = []
    for i in range(count):
        terms = [(i,1)]
        if i>=n:
            terms.append((i-n,-1))
            if not identity:
                terms.append((i-i%n-n+(i+1)%n,-1))
        rows.append(terms)
    parent = [-1]*(q**count)
    def find(x):
        while parent[x]!=x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    sizes = [0]*len(parent)
    alive = 0
    result = []
    for cap in range(count+1):
        for positions in combinations(range(count),cap):
            for values in product(range(1,q),repeat=cap):
                x = sum(a*powers[j] for j,a in zip(positions,values))
                parent[x],sizes[x] = x,1
                alive += 1
                for row in rows:
                    for scale in range(1,q):
                        y = x
                        for j,b in row:
                            before = x//powers[j]%q
                            y += ((before+scale*b)%q-before)*powers[j]
                        if parent[y]<0:
                            continue
                        a,b = find(x),find(y)
                        if a!=b:
                            if sizes[a]<sizes[b]:
                                a,b = b,a
                            parent[b] = a
                            sizes[a] += sizes[b]
                            alive -= 1
        if cap:
            targets = [find(a*powers[h*n]) for a in range(q)]
            # Test the true value indicator minus 1 over characteristic
            # 2 for ternary sums, 3 for binary sums.
            p = 5-q
            yes = all((targets.count(r)-q*(targets[0]==r))%p==0 for r in set(targets))
            result.append([alive,sizes[find(0)],len(set(targets)),int(yes)])
    need(alive==1 and sizes[find(0)]==q**count)
    return dict(q=q,n=n,h=h,identity=identity,caps=result)

def transfer(q,n,h,i,j):
    # One entry, recomputing both children. No powered matrix is stored.
    if h==1:
        return int(j in (i,(i+1)%n))
    v = 0
    for k in range(n):
        a = transfer(q,n,h//2,i,k)
        b = transfer(q,n,h-h//2,k,j)
        v = (v+a*b)%q
    return v

def solve(q,x,h,z,borrow):
    acc = 0
    for j in range(len(x)):
        a = transfer(q,len(x),h,0,j)
        for b in range(2):
            v = x[j]>>b&1
            if borrow:
                acc = (acc-a*(1<<b)*z)%q
                z ^= v
                # The signed change of the bank is +/-1 when v=1.
                # Subtracting the initial value alone would lose its sign.
                acc = (acc+a*(1<<b)*z)%q
                z ^= v
                acc = (acc+2*a*(1<<b)*(z&v))%q
            else:
                acc = (acc+a*(1<<b)*v)%q
    return acc,z

def escape(n):
    results = {}
    for q in (2,3):
        rows = []
        for x in product(range(q),repeat=n):
            a = list(x)
            for _ in range(n):
                a = [(a[i]+a[(i+1)%n])%q for i in range(n)]
            for z in (0,1):
                need(solve(q,x,n,z,False)==solve(q,x,n,z,True)==(a[0],z))
            rows.append(a[0])
        results[q] = rows
    yes = bad = runs = 0
    for a,b,z in product(results[2],results[3],range(2)):
        yes += int(a==b==0)
        runs += 1
        bad += int((z&0)!=z)
    return dict(n=n,seeded=runs,accepted=yes,erased=bad)

def s5():
    result = []
    for step in (S5.step_lr,S5.step_rl):
        derivatives = [step(q,0)[1]^step(q,1)[1] for q in range(120)]
        need(set(derivatives)=={0,1})
        result.append([derivatives.count(0),derivatives.count(1)])
    return result

def run():
    data = {'sources':{p.name:sha256(p.read_bytes()).hexdigest() for p in
                       [Path(__file__),CORE/'core_wall2_harness.py']}}
    data['paths'] = [graph(q,n,h) for q,n,h in product((2,3),(2,3),(1,2))]
    data['paths'] += [graph(q,4,1,ident) for q,ident in product((2,3),(False,True))]
    data['direct'] = [escape(n) for n in (2,3,4)]
    data['s5_bit_derivative'] = s5()
    return data

if __name__=='__main__':
    need(sys.argv[1:] in (['--check'],['--record'],['--preview']))
    data = run()
    result = json.dumps(data,sort_keys=True,indent=2)+'\n'
    out = HERE/'global_promotion.json'
    if '--record' in sys.argv:
        with out.open('x') as f:
            f.write(result)
    if '--check' in sys.argv:
        need(out.read_text()==result)
    for t in data['paths']:
        print(t['q'],t['n'],t['h'],t['identity'],t['caps'][:3])
    print(data['direct'],data['s5_bit_derivative'])
