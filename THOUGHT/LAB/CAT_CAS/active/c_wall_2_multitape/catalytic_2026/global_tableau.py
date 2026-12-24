"""Local truth, global support, restoration and a final-cell control.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_tableau
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: mathematical checks only
Research-Gate: diagnostic exact proof witnesses
CONSTRUCTION INPUTS: gate equations, read-only base bits, size and one dirty bit
VERIFICATION INPUTS: direct truth, logged supports, immutable oracle, return snapshots
REPRO: python3 -B global_tableau.py --check
"""
from hashlib import sha256
from itertools import product, combinations
from pathlib import Path
import sys
import json

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0, str(CORE))
from core_wall2_harness import S5, oracle_balanced_s5_pingpong

def need(ok):
    if not ok:
        raise ValueError('failed a proof obligation')

def local(kind):
    rows = [(a,b,a^b if kind=='xor' else a&b) for a,b in product(range(2),repeat=2)]
    # A pattern fixes any subset of the three values. Classify by truth column.
    classes = {}
    for pat in product((-1,0,1),repeat=3):
        col = tuple(all(p<0 or p==v for p,v in zip(pat,row)) for row in rows)
        if any(col):
            classes.setdefault(col,[]).append(pat)
    pairs = 0
    for pats in classes.values():
        for p,q in combinations(pats,2):
            pairs += 1
            if kind=='xor':
                need(min(sum(i>=0 for i in a) for a in (p,q)) >= 2)
    return pairs

def triangle(n, x, xor):
    values = {(i,i):x>>i&1 for i in range(n)}
    for length in range(1,n):
        for i in range(n-length):
            j = i+length
            a,b = values[i,j-1],values[i+1,j]
            values[i,j] = a^b if xor else a&b
    return values

def xor_support(h):
    # Mask bit numbers in apex-first order. Free base facts count when live.
    vertices = [(i,i+d) for d in reversed(range(h+1)) for i in range(h+1-d)]
    index = {v:1<<i for i,v in enumerate(vertices)}
    base = sum(index[i,i] for i in range(h+1))
    rules = {}
    for (i,j),v in index.items():
        if i==j:
            continue
        triple = v | index[i+1,j] | index[i,j-1]
        for a,b in combinations((v,index[i+1,j],index[i,j-1]),2):
            rules.setdefault(a,[]).append((a|b,triple))
    # All nontrivial equalities in the true component of an XOR triangle
    # replace two or three chosen members by any other pair or triple.
    # Including local facts again in the multiplying context is allowed.
    for cap in range(1,h+2):
        seen = {0}
        stack = [0]
        while stack:
            s = stack.pop()
            if s == 1:
                break
            nxt = []
            free = base
            while free:
                b = free & -free
                free -= b
                nxt.append(s^b)
            old = s
            while old:
                a = old & -old
                old -= a
                for pair,t in rules.get(a,()):
                    if s&pair!=pair:
                        continue
                    nxt.append(s|t)
                    v = t
                    while v:
                        b = v&-v
                        v -= b
                        nxt.append((s|t)^b)
            for key in nxt:
                if key.bit_count()<=cap and key not in seen:
                    seen.add(key)
                    stack.append(key)
        if cap <= h:
            need(1 not in seen)
        else:
            return dict(h=h,excluded=h,states_at_h=below,reached_at_h_plus_one=1 in seen)
        below = len(seen)

def and_path(n,x):
    # The path is generated from x alone. This verifier checks every
    # transition against *all* local truth rows, even those off the run.
    live = {}
    peak = moves = 0
    def move(remove,add,context,cell,bit):
        nonlocal peak,moves
        if cell[0]==cell[1]:
            vals = [{cell:x>>cell[0]&1}]
        else:
            i,j = cell
            vals = [{(i,j-1):a,(i+1,j):b,cell:a&b} for a,b in product(range(2),repeat=2)]
        need(all(live.get(v)==bit for v in remove+context))
        need(all(v not in live for v in add))
        for row in vals:
            need(all(row[v]==bit for v in remove+context) ==
                 all(row[v]==bit for v in add+context))
        for v in remove:
            del live[v]
        for v in add:
            live[v] = bit
        peak = max(peak,len(live))
        moves += 1
    def toggle(step,a,b,bit):
        if b==a+1:
            u,v = step(a),step(b)
            cell = u if bit else v
            old,new = ([v],[]) if v in live else ([],[v])
            move(old,new,[u],cell,bit)
        else:
            m = (a+b)//2
            toggle(step,a,m,bit)
            toggle(step,m,b,bit)
            toggle(step,a,m,bit)
    bad = next((i for i in range(n) if not x>>i&1),None)
    if bad is not None:
        def step(k):
            return max(0,bad-k),max(bad,k)
        move([],[(bad,bad)],[],(bad,bad),0)
        if n>1:
            toggle(step,0,n-1,0)
            move([(bad,bad)],[],[],(bad,bad),0)
    else:
        move([],[(0,0)],[],(0,0),1)
        for j in range(1,n):
            move([],[(j,j)],[],(j,j),1)
            def prefix(k):
                return (k,j-1)
            for k in reversed(range(j)):
                if k:
                    toggle(prefix,0,k,1)
                move([(k+1,j)],[(k,j)],[(k,j-1)],(k,j),1)
                if k:
                    toggle(prefix,0,k,1)
            move([(0,j-1)],[],[(0,j)],(0,j),1)
    need(live=={(0,n-1):int(bad is None)})
    return peak,moves

def tap(seed,b,parity):
    parity ^= seed
    seed ^= b
    parity ^= seed
    seed ^= b
    return parity,seed

def xor_direct(n,x,seed):
    parity = 0
    for i in range(n):
        if i & (n-1) == i:
            parity,seed = tap(seed,x>>i&1,parity)
    return parity,seed

def core():
    cells = []
    for step in (S5.step_lr,S5.step_rl):
        columns = [[step(q,b) for b in (0,1)] for q in range(120)]
        need(len({v for row in columns for v in row})==240)
        unary = [q for q,row in enumerate(columns) if row[0][1]==row[1][1]]
        p,r = unary[0],next(q for q in range(120) if q not in unary)
        rectangle = columns[p]+columns[r]
        need(sum(t for _,t in rectangle)%2==1)
        cells.append(dict(incoming_head_forces_bit=len(unary),rows=[p,r],images=rectangle))
    total = 0
    for w in range(1,7):
        for bits in product(range(2),repeat=w):
            tape = list(bits)
            q = S5.id_elem
            for t in range(w):
                step = S5.step_rl if t%2 else S5.step_lr
                for j in (reversed(range(w)) if t%2 else range(w)):
                    q,tape[j] = step(q,tape[j])
            need((q,tuple(tape)) == oracle_balanced_s5_pingpong(bits,w))
            rect = cells[(w-1)%2]['images']
            need(tape[j] ^ (sum(b for _,b in rect)%2) != tape[j])
            total += 1
    return cells,total

def run():
    data = {'sha256':{p.name:sha256(p.read_bytes()).hexdigest() for p in
                      [Path(__file__),CORE/'core_wall2_harness.py']}}
    data['local_pairs'] = {k:local(k) for k in ('and','xor')}
    data['xor_support'] = [xor_support(h) for h in range(1,6)]
    data['and'] = []
    seeded = wrong = 0
    for n in range(1,6):
        traces = []
        for x in range(1<<n):
            expected = triangle(n,x,True)[0,n-1]
            a = triangle(n,x,False)[0,n-1]
            need(a == int(x==(1<<n)-1))
            traces.append(and_path(n,x))
            for z in range(2):
                y,back = xor_direct(n,x,z)
                need((y,back)==(expected,z))
                seeded += 1
                wrong += int((back & 0)!=z)
        data['and'].append(dict(n=n,peak=max(p for p,_ in traces),ones=traces[-1]))
    data['large_and'] = [and_path(32,x) for x in (2**32-1,2**32-1-2**13)]
    need(wrong*2==seeded)
    data.update(seeded=seeded,erased=wrong,core=core())
    return json.dumps(data,sort_keys=True,indent=2)+'\n'

if __name__=='__main__':
    need(sys.argv[1:] in (['--record'],['--check'],['--preview']))
    out = HERE/'global_tableau.json'
    result = run()
    if '--record' in sys.argv:
        with out.open('x') as f:
            f.write(result)
    if '--check' in sys.argv:
        need(out.read_text()==result)
    print(result)
