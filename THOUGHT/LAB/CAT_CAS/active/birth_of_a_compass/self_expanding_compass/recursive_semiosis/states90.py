"""Reader 90. Learn a confidence register from experiments on error histories.

FRAME: bridge
CONSTRUCTION INPUTS: terminal errors on forced histories and prior natural feedback
VERIFICATION INPUTS: future labels, hidden graph and paired scores
CARRIER: catalytic_tape
REPRO: python3 -B states90.py check && python3 -B score90.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct predictive confidence states from erased feedback
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic software, no hardware claim
"""
from itertools import product
from hashlib import sha256
from pathlib import Path
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
GATE = HERE.parents[4]/'_research/gates/compass-semiosis'
BASES = dict(cycles90=900000,permutations90=901000,iid90=902000)
WORDS = [''.join(p) for k in range(10) for p in product('01',repeat=k)]
SHORT = WORDS[:31]


def world(seed):
    r = np.random.default_rng(seed)
    if seed >= 902000:
        return np.array([[0,0]]), np.array([.25])
    if seed < 901000:
        step = np.stack([np.arange(4),np.roll(np.arange(4),-1)],1)
    else:
        perm = r.permutation(5)
        step = np.stack([np.roll(perm,-1)[np.argsort(perm)],r.permutation(5)],1)
    return step, np.where(r.permutation(len(step))<2,.43,.07)


def natural(seed,channel):
    step,rates = world(seed)
    u = np.random.default_rng([seed,channel]).random((96,64))
    state = np.zeros(64,int)
    errors = []
    for row in u:
        e = (row<rates[state]).astype(int)
        errors.append(e)
        state = step[state,e]
    return np.array(errors)


def calibration(seed):
    step,rates = world(seed)
    # Independent terminal replicas, batched by binomial sampling.
    ids = {'':0}
    for w in WORDS[1:]:
        ids[w] = step[ids[w[:-1]],int(w[-1])]
    return np.random.default_rng([seed,1]).binomial(512,rates[list(ids.values())])


def invent(bank, immediate=False):
    # No access to world, rate levels, source type or number of states.
    lookup = dict(zip(WORDS,bank/512,strict=True))
    tests = [''] if immediate else SHORT
    rows = np.array([[lookup[h+q] for q in tests] for h in WORDS[:63]])
    groups = [np.arange(len(SHORT))]
    log = []
    while True:
        best = .18
        split = None
        for k,ids in enumerate(groups):
            z = rows[ids]
            spans = np.ptp(z,axis=0)
            j = int(spans.argmax())
            if spans[j]>best:
                lo,hi = ids[z[:,j].argmin()],ids[z[:,j].argmax()]
                best = spans[j]
                mid = (rows[lo,j]+rows[hi,j])/2
                split = k,j,lo,hi,mid
        if split is None:
            break
        k,j,lo,hi,mid = split
        ids = groups.pop(k)
        mask = rows[ids,j]<mid
        groups.extend([ids[mask],ids[~mask]])
        log.append([SHORT[lo],SHORT[hi],tests[j],rows[lo,j],rows[hi,j]])
    selected = sorted({0}|{tests.index(z[2]) for z in log})
    centers = np.array([rows[g].mean(0)[selected] for g in groups])
    edges = []
    for g in groups:
        # Breadth order puts the two children of row i at 2i+1 and 2i+2.
        targets = rows[2*g[:,None]+np.array([1,2])].mean(0)[:,selected]
        edges.append(((targets[:,None,:]-centers)**2).sum(2).argmin(1).tolist())
    return dict(start=next(k for k,g in enumerate(groups) if 0 in g),
                rates=centers[:,0].tolist(),edges=edges,witnesses=log)


def keys(e):
    # Include a sentinel for short suffixes. Every key precedes its label.
    count = e.cumsum(0)-e
    clock = np.broadcast_to(np.arange(len(e))[:,None],e.shape)
    for k in range(2,7):
        yield 'count'+str(k),count%k
        yield 'clock'+str(k),clock%k
    for k in range(1,10):
        code = np.ones(e.shape[1],int)
        out = []
        for v in e:
            out.append(code)
            code = (2*code+v) if len(out)<=k else (2**k+(2*code+v)%(2**k))
        yield 'suffix'+str(k),np.array(out)


def train(seed):
    bank = calibration(seed)
    e = natural(seed,2)
    return dict(final=invent(bank),immediate=invent(bank,True),
                shuffled=invent(np.random.default_rng([seed,3]).permutation(bank)),
                digest=sha256(bank.astype('<i8').tobytes()+e.astype('u1').tobytes()).hexdigest())


def store(path,obj):
    text = json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n'
    if sys.argv[1]=='check':
        assert path.read_text()==text
    else:
        with path.open('x') as f:
            f.write(text)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['check'],['record']):
        raise SystemExit('Use check or record with assertions')
    graphs = {str(i):train(i) for base in BASES.values() for i in range(base,base+24)}
    store(HERE/'graphs90.json',graphs)
    for base in BASES.values():
        print(base,[len(graphs[str(i)]['final']['rates']) for i in range(base,base+24)])
