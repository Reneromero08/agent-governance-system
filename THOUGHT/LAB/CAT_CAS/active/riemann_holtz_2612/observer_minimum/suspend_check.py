"""Query boundaries, live intervals and recursively supplied field coordinates.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: coordinate_suspension
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error suspend_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import product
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
from candidates import cand_s5_regen as prior
S = core.S5
P = 257


def midpoint(n,q):
    if q==1:
        return 1
    return n*(midpoint(n,q//2)+midpoint(n,q-q//2))


def amplified():
    rows = []
    for k in range(1,8):
        w = 1<<k
        for r in (k,w):
            q = midpoint(1<<r,w)
            assert q == 1<<((r+1)*k)
            # A fixed schedule touches a queried leaf in each unit call.
            rows.append(dict(w=w,r=r,log2_local=q.bit_length()-1,
                             log2_nested=pow(q,w).bit_length()-1))
    # Finite witness for a seed-dependent number of calls. Partition
    # the pre-query states into disjoint paths of unequal lengths.
    seed_paths = []
    for d in range(1,7):
        n = 1<<d
        paths = [[(0,0)]+[(1,i) for i in range(n)]]+[[(0,i)] for i in range(1,n)]
        assert len({p for path in paths for p in path})==2*n
        for seed,path in enumerate(paths):
            live = (0,seed)
            for state in path:
                assert live==state
                label,tape = live
                if label==0:
                    live = (1,0) if tape==0 else (2,tape)
                else:
                    live = (1,tape+1) if tape<n-1 else (2,0)
            assert live==(2,seed)
        seed_paths.append([d,sum(map(len,paths))//n,max(map(len,paths))])
    return dict(bills=rows,restoration=seed_paths)


def base(i,h,n):
    return ((2*h+1)*i+h)%n


def interp(address,row):
    v = 0
    for j,bit in enumerate(row):
        term = bit
        for r,x in enumerate(address):
            term = term*(x if (j>>r)&1 else 1-x)%P
        v += term
    return v%P


def rolling(words,x,coupled,boolean):
    n = len(x)
    w = len(words[0])
    k = w.bit_length()-1
    for h,word in enumerate(words,1):
        raw = tuple(bit^(x[j] if coupled else 0) for j,bit in enumerate(word))
        _,row = core.oracle_balanced_s5_pingpong(raw,w)
        nxt = []
        for i in range(n):
            b = base(i,h,n)
            z = [x[(b+j)%n] for j in range(k)]
            if boolean:
                bit = row[sum(v<<j for j,v in enumerate(z))]
                y = x[(b+k+bit)%n]
            else:
                v = interp(z,row)
                y = (1-v)*x[(b+k)%n]+v*x[(b+k+1)%n]
            nxt.append(y%P)
        x = nxt
    return x


def nested(words,x,mode,poison=False,broken=False):
    hmax = len(words)
    w = len(words[0])
    n = len(x)
    k = w.bit_length()-1
    held = mode=='held'
    fast = mode in ('shortcut','coupled','lazy')
    coupled = mode in ('coupled','lazy')
    cap = w*hmax if held else (w-1)*hmax+1 if coupled else w
    pool = [None]*cap
    count = Counter()
    index = max(hmax,n).bit_length()
    frame = 9*k+8*index+80
    driver = 8*index+48
    inv = [S.mul[g].index(0) for g in (S.gL0,S.gL1)] if mode=='lazy' else None

    def build(h,start):
        q = 0
        word = words[h-1]
        if mode=='lazy':
            # Make the entire first pass without retaining the input.
            for j in range(w):
                q,_ = S.step_lr(q,word[j]^call(h-1,j,start))
            before = q
            for j in range(w-1,-1,-1):
                bit = word[j]^call(h-1,j,start+w-1-j)
                mid = bit^S.nlL[before]
                before = S.mul[before][inv[bit]]
                q,pool[start+w-1-j] = S.step_rl(q,mid)
            assert before==0
            for j in range(w//2):
                a,b = start+j,start+w-1-j
                pool[a],pool[b] = pool[b],pool[a]
            initial = 2
        else:
            for j in range(w):
                bit = call(h-1,j,start+j) if coupled else 0
                pool[start+j] = word[j]^bit
            initial = 0
        count['rows'] += 1
        count['public_reads'] += w*(1+int(mode=='lazy'))
        count['products'] += w*w+w*int(mode=='lazy')
        count['pool_peak'] = max(count['pool_peak'],start+w)
        for t in range(initial,w):
            op = S.step_rl if t%2 else S.step_lr
            for j in (range(w-1,-1,-1) if t%2 else range(w)):
                q,pool[start+j] = op(q,pool[start+j])

    def call(h,i,start):
        if not h:
            count['leaf'] += 1
            return x[i]
        b = base(i,h,n)
        if held:
            build(h,start)
        child = start+w*held
        address = [call(h-1,(b+j)%n,child) for j in range(k)]
        if not held:
            build(h,start)
        if fast:
            v = pool[start+sum(bit<<j for j,bit in enumerate(address))]
        else:
            v = 0
            for j in range(w):
                term = pool[start+j]
                for r,z in enumerate(address):
                    term = term*(z if (j>>r)&1 else 1-z)%P
                v = (v+term)%P
            count['field_products'] += w*k+2
        if broken:
            v = (1-v)%P
        if poison:
            for j in range(w):
                pool[start+j] = 12345
        if fast:
            return call(h-1,(b+k+v)%n,start)
        lo = call(h-1,(b+k)%n,child)
        hi = call(h-1,(b+k+1)%n,child)
        return ((1-v)*lo+v*hi)%P

    got = call(hmax,0,0)
    assert count['pool_peak']==cap
    count['charged'] = cap+driver+hmax*frame
    count['frame'] = frame
    count['driver'] = driver
    return got,dict(count)


def fixtures():
    for data in product((0,1),repeat=8):
        yield [data[:2],data[2:4]],data[4:],True
    rng = Random(22062004)
    for w,h in ((2,3),(4,4),(8,5),(16,4)):
        for bo in (True,True,False,False):
            words = [tuple(rng.randrange(2) for _ in range(w)) for _ in range(h)]
            x = tuple(rng.randrange(2) if bo else rng.randrange(2,P) for _ in range(w*w))
            yield words,x,bo


def compare(coupled):
    records = {}
    for words,x,bo in fixtures():
        if coupled and not bo:
            continue
        w,h = len(words[0]),len(words)
        key = f'{w}-{h}-{int(bo)}'
        row = records.setdefault(key,dict(w=w,h=h,boolean=bo,answers=[],costs={},faults=0))
        value = rolling(words,x,coupled,bo)[0]
        row['answers'].append(value)
        modes = ['coupled','lazy'] if coupled else ['held','shared']+(['shortcut'] if bo else [])
        for mode in modes:
            got,cost = nested(words,x,mode)
            assert value==got and cost==row['costs'].setdefault(mode,cost)
            if mode!='held':
                assert nested(words,x,mode,poison=True)[0]==got
        if not coupled:
            row['faults'] += int(nested(words,x,'shared',broken=True)[0]!=value)
    return list(records.values())


class Probes:
    def __init__(self,x):
        self.x = x
        self.trace = []

    def __len__(self):
        return len(self.x)

    def __getitem__(self,i):
        if i>=len(self.x):
            raise IndexError
        self.trace.append(i)
        return self.x[i]


def boundary():
    rng = Random(20261207)
    records = []
    for w in (8,16,32,64,128):
        digest = sha256()
        for _ in range(2):
            x = tuple(rng.randint(0,1) for _ in range(w))
            expected = core.oracle_balanced_s5_pingpong(x,w)
            meter = core.SpaceMeter()
            source = Probes(x)
            assert core._baseline_direct_s5(source,w,S,meter)==expected
            assert source.trace==list(range(w))
            meter.assert_balanced()
            tape = []
            for bit in source.trace:
                loaded = len(tape)
                tape.append(x[bit])
            assert loaded==w-1
            state = Counter()
            def count(key,*args):
                state[key] += 1
            arb = Probes(x)
            other = core.SpaceMeter()
            assert prior.evaluate(arb,w,S,other,audit=count)==expected
            other.assert_balanced()
            assert state['scan']==w+1 and len(arb.trace)==w*state['scan']
            assert arb.trace[-w:]==list(range(w))
            digest.update(bytes([*x,expected[0],*expected[1]]))
        records.append(dict(w=w,digest=digest.hexdigest(),direct_prefix=loaded,
                            direct=w+6*w.bit_length()+32,bare=meter.peak_total_bits,
                            cursor_prefix=7*w,cursor=other.peak_total_bits,
                            cursor_calls=len(arb.trace),cursor_cells=state['cell']))
    return records


def main():
    files = [Path(__file__),Path(core.__file__),Path(prior.__file__),HERE/'SUSPEND.md',
             HERE/'suspend_audit.py',HERE/'endpoint_audit.py',HERE/'endpoint_receipt.json']
    result = dict(sources={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
                  general=amplified(),public=compare(False),coupled=compare(True),
                  boundary=boundary())
    harness = core.evaluate_balanced_s5_solver(prior.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result,sort_keys=True,indent=2)+'\n'
    path = HERE/'suspend_receipt.json'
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
