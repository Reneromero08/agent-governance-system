"""Find collisions in pooled measurements and write a small context program per cut.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_relevance.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize contextual measurements after a failed scalar search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from itertools import combinations,permutations
import numpy as np

from archive_beam import expand
from byte_induction import run,BASE

LEVELS = (0,85,170,255)


def grid_index(x):
    rows = {tuple(t):i for i,t in enumerate(x.tolist())}
    from itertools import product
    return np.asarray([rows[t] for t in product(LEVELS,repeat=x.shape[1])])


def views(x,y):
    n = x.shape[1]
    raw = y[grid_index(x)].reshape((4,)*n)
    for size in range(2,n):
        for axes in combinations(range(n),size):
            rest = tuple(i for i in range(n) if i not in axes)
            table = raw.transpose(axes+rest).reshape(4**size,-1)
            yield list(axes),table


def labels(rows):
    return np.unique(rows,axis=0,return_inverse=True)[1].reshape(-1)


def discover(x,y):
    programs = []
    comparisons = 0
    for axes,t in views(x,y):
        state = labels(np.sort(t,axis=1))
        reads = []
        while len(reads)<3 and state.max()<4:
            a,b = np.triu_indices(len(state),1)
            same = state[a]==state[b]
            a,b = a[same],b[same]
            comparisons += len(a)*t.shape[1]
            split = t[a]!=t[b]
            c = int(split.sum(axis=0).argmax())
            if not split[:,c].any():
                break
            i = int(split[:,c].argmax())
            u,v = int(a[i]),int(b[i])
            reads.append(dict(context=c,pair=[u,v],responses=[int(t[u,c]),int(t[v,c])],
                              separates=int(split[:,c].sum())))
            state = labels(np.column_stack((state,t[:,c])))
        programs.append(dict(axes=axes,reads=reads,classes=int(state.max())+1))
    return dict(programs=programs,comparisons=comparisons)


def compile_codes(x,y,obj,mode,seed):
    # Match only equality patterns. Compile each renaming to a byte string
    # for lookup on candidate vectors. No transfer program is in this map.
    rng = np.random.default_rng(seed+30000000)
    coords = x[grid_index(x)]//85
    codes = {}
    for number,((axes,t),p) in enumerate(zip(views(x,y),obj['programs'],strict=True)):
        assert axes==p['axes']
        pooled = labels(np.sort(t,axis=1))
        state = pooled.copy()
        if mode=='full':
            state = labels(t)
        elif mode=='fixed':
            state = labels(np.column_stack((pooled,t[:,0])))
        elif mode!='pooled':
            for read in p['reads']:
                c = read['context']
                u,v = read['pair']
                assert state[u]==state[v] and t[u,c]!=t[v,c]
                state = labels(np.column_stack((state,t[:,c])))
            assert int(state.max())+1==p['classes']
            if mode=='shuffled':
                for group in np.unique(pooled):
                    ids = np.flatnonzero(pooled==group)
                    state[ids] = rng.permutation(state[ids])
        count = int(state.max())+1
        if 2<=count<=4:
            idx = np.ravel_multi_index(coords[:,axes].T,(4,)*len(axes))
            for perm in permutations(LEVELS,count):
                values = np.array(perm,dtype=np.int16)[state[idx]]
                codes.setdefault(values.tobytes(),[]).append(number)
    return codes


def trace(tree,x,macro,codes,obj):
    grid = x[grid_index(x)]
    found = []
    def visit(t,path):
        if not isinstance(t,list):
            return
        if path:
            code = expand(t,[BASE,macro])
            z = run(code,grid.T)
            for n in codes.get(z.tobytes(),[]):
                p = obj['programs'][n]
                if p['reads']:
                    axes = p['axes']
                    rest = [i for i in range(x.shape[1]) if i not in axes]
                    order = axes+rest
                    values = z.reshape((4,)*x.shape[1]).transpose(order).reshape(4**len(axes),-1)
                    u,v = p['reads'][0]['pair']
                    assert values[u,0]!=values[v,0]
                    found.append(dict(path=path,program=n,code=code,values=[int(values[u,0]),int(values[v,0])]))
        visit(t[2],path+[2])
        visit(t[3],path+[3])
    visit(tree,[])
    return found
