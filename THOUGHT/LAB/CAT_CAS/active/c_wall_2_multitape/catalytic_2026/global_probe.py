"""Final-bit verification using an implicit graph of independent probe effects.

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_probe
CORE_TARGET: balanced_s5_pingpong, last written bit
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: proof check with exhaustive small transfer, no full-core candidate
Research-Gate: diagnostic global certificate and negative control
CONSTRUCTION INPUTS: input bits, immutable transition maps, proposed selectors
VERIFICATION INPUTS: true chronological runs, explicit probes and return snapshots
REPRO: python3 -B global_probe.py --check
"""
import json
import sys
from pathlib import Path
from hashlib import sha256
from itertools import product

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0,str(CORE))
from core_wall2_harness import S5,oracle_balanced_s5_pingpong

def need(ok):
    if not ok:
        raise ValueError('proof check failed')

def dot(a,b):
    return (a&b).bit_count()&1

def circuit(gates,x,read):
    # Wires 0,1 are data and 2 is constant one. Each gate appends a wire.
    v = x | 4
    predicted = 0
    for i,(a,b) in enumerate(gates):
        s = v>>a&1
        predicted |= s<<i
        v |= (s&(v>>b))<<(3+i)
    return dot(v,read),predicted

def verifier(gates,x,c,read,z):
    # Genuine entry recursion. Multiply only the requested entry, no
    # stored matrix, state vector, graph, visited marks or prefix answers.
    m = len(gates)
    def entry(a,b,r,j):
        if b==a:
            return int(r==j)
        if b==a+1:
            if r<3+a:
                return int(r==j)
            return (c>>a&1)*int(gates[a][1]==j)
        mid = (a+b)//2
        acc = 0
        for k in range(mid+3):
            if entry(mid,b,r,k):
                acc ^= entry(a,mid,k,j)
        return acc
    def transfer(i,j):
        # -1 is the fixed initial column. m is the final scalar.
        nonlocal z
        u = x|4 if i<0 else 1<<(i+3)
        v = read if j==m else 1<<gates[j][0]
        if j<m and c>>j&1:
            v ^= 4
        result = 0
        for r in range(j+3):
            if v>>r&1:
                for k in range(i+4):
                    if u>>k&1:
                        result ^= z
                        z ^= entry(i+1,j,r,k)
                        result ^= z
                        z ^= entry(i+1,j,r,k)
        return result
    def reaches(i,j,bound):
        if i==j:
            return True
        if bound==1:
            return (i,j)!=(-1,m) and bool(transfer(i,j))
        a = bound//2
        return any(reaches(i,b,a) and reaches(b,j,a) for b in range(i,j+1))
    reject = reaches(-1,m,1<<m.bit_length())
    return None if reject else transfer(-1,m),z

def literal(gates,x,c,read,probes):
    v = x|4
    for i,(a,b) in enumerate(gates):
        pred = c>>i&1
        value = (pred & (v>>b)) ^ (((v>>a)^pred)&(probes>>i)&1)
        v |= value<<(3+i)
    return dot(v,read)

def scalar_tests():
    count = passing = damaged = varying = 0
    for gates in product(product(range(3),repeat=2),product(range(4),repeat=2)):
        for x in range(4):
            for read in (8,16,24):
                truth,actual = circuit(gates,x,read)
                valid = []
                for c in range(4):
                    images = {literal(gates,x,c,read,z) for z in range(4)}
                    need(truth in images)
                    for z in (0,1):
                        ans,back = verifier(gates,x,c,read,z)
                        need(ans==(truth if len(images)==1 else None) and z==back)
                        count += 1
                        damaged += int((back&0)!=z)
                    if len(images)==1:
                        valid.append(c)
                        passing += 1
                need(actual in valid)
                free = 0
                for c in valid:
                    free |= actual^c
                need(len(valid)==1<<free.bit_count())
                varying += int(bool(free))
    # The unprobed output is a AND b XOR a AND d.
    # With a=1, b=0, d=1, wrong zeros cancel if probes are coupled.
    gates = ((0,1),(0,2))
    bad = {literal(gates,1,0,24,z) for z in (0,3)}
    need(bad=={0} and circuit(gates,1,24)[0]==1 and verifier(gates,1,0,24,0)[0] is None)
    # A real cancellation: a product feeds two later copies with
    # selector 1. Their contributions to the requested XOR cancel.
    twin = ((0,1),(2,3),(2,3))
    need(all(verifier(twin,3,c,48,0)[0]==0 for c in (6,7)))
    return dict(seeded=count,pass_strings=passing,erased=damaged,free_cases=varying,
                tied_wrong=1,cancelled_first=1)

def schedule(w):
    return [(r%2,j) for r in range(w)
            for j in (reversed(range(w)) if r%2 else range(w))]

steps = (S5.step_lr,S5.step_rl)
# Verifier-side preprocessing of the two constant tables.
pull = [[[fn(q,b)[0] for q in range(120)] for b in range(2)] for fn in steps]
flips = [bytes(S5.nlL),bytes(S5.nlR)]
blank = bytes(120)

def physical(x):
    tape = list(x)
    q = S5.id_elem
    trace = []
    for d,j in schedule(len(x)):
        trace.append(tape[j])
        q,tape[j] = steps[d](q,tape[j])
    need(oracle_balanced_s5_pingpong(x,len(x))==(q,tuple(tape)))
    return trace,tape[j]

def visible(w,c):
    # Full backwards graph traversal to check the small cases. Each
    # visible probe starts a new demand for the selected old tape bit.
    events = schedule(w)
    live = set()
    todo = [len(events)]
    while todo:
        j = todo.pop()
        site = events[j if j<len(events) else -1][1]
        f = blank
        for i in reversed(range(j)):
            d,k = events[i]
            if k==site:
                f = bytes(a^b for a,b in zip(f,flips[d]))
            if f==blank:
                continue
            left,right = (bytes(map(f.__getitem__,p)) for p in pull[d])
            if left!=right and i not in live:
                live.add(i)
                todo.append(i)
            f = right if c[i] else left
    return live

def baseline(x,c):
    # Recompute each requested old bit from only its prefix of guesses.
    events = schedule(len(x))
    def bit(i,j):
        q,b = S5.id_elem,x[j]
        for a in range(i):
            d,k = events[a]
            q,out = steps[d](q,c[a])
            if k==j:
                b ^= out^c[a]
        return b
    diff = {i for i,(_,j) in enumerate(events) if bit(i,j)!=c[i]}
    return diff,bit(len(events),events[-1][1])

def core_test(w):
    total = accepted = wrong_constant = 0
    for x in product(range(2),repeat=w):
        real,truth = physical(x)
        if w<=3:
            candidates = product(range(2),repeat=w*w)
        else:
            candidates = [real,[1-v for v in real]]
        for c in candidates:
            live = visible(w,c)
            need(len(live)==w*w)
            diff,val = baseline(x,c)
            ok = not (live&diff)
            need(ok==(tuple(real)==tuple(c)))
            if ok:
                need(val==truth)
            total += 1
            accepted += int(ok)
            wrong_constant += int(not ok and val==truth)
    return dict(width=w,tested=total,accepted=accepted,
                rejected_with_right_baseline=wrong_constant)

if __name__=='__main__':
    need(sys.argv[1:] in (['--preview'],['--record'],['--check']))
    data = dict(source={f.name:sha256(f.read_bytes()).hexdigest() for f in
                        (Path(__file__),CORE/'core_wall2_harness.py')},
                scalar=scalar_tests(),core=[core_test(w) for w in range(1,7)])
    result = json.dumps(data,indent=2,sort_keys=True)+'\n'
    out = HERE/'global_probe.json'
    if '--record' in sys.argv:
        with out.open('x') as f:
            f.write(result)
    if '--check' in sys.argv:
        need(out.read_text()==result)
    print(result)
