"""Maple learner. Receives only vector columns and binary training outcomes.

FRAME: readout
OFF-FRAME: minimum sufficient columns of a labeled table and generic expression induction
CARRIER: catalytic_tape
REPRO: bash maple.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover transferable statistics from label contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software, finite tables and supplied expression primitives
"""
from itertools import combinations
from types import SimpleNamespace, FunctionType
import numpy as np
import kauri as K


class Table:
    """Lossless dictionary compression. Identifiers have no numerical use in a rule."""
    def __init__(self, columns):
        self.data = {}
        self.ids = {}
        for k, v in columns.items():
            self.data[k], ids = np.unique(v, axis=0, return_inverse=True)
            self.ids[k] = ids.reshape(-1)
        self.keys = sorted(columns)
        self.n = len(self.ids[self.keys[0]])
        self.cache = {}

    def view(self, keys):
        keys = tuple(keys)
        if keys not in self.cache:
            ids = np.stack([self.ids[k] for k in keys], axis=1)
            unique, back = np.unique(ids, axis=0, return_inverse=True)
            self.cache[keys] = ({k:self.data[k][unique[:,j]] for j,k in enumerate(keys)},
                                back.reshape(-1))
        return self.cache[keys]


def support(table, y):
    """Each differently labeled collision requires touching its difference set."""
    ids = np.stack([table.ids[k] for k in table.keys], axis=1)
    clauses = []
    log = []
    for size in range(len(table.keys)+1):
        for subset in combinations(range(len(table.keys)), size):
            if any(not d.intersection(subset) for d in clauses):
                continue
            seen = {}
            for i, row in enumerate(ids[:,list(subset)]):
                j = seen.setdefault(row.tobytes(), i)
                if y[i] != y[j]:
                    diff = set(np.flatnonzero(ids[i] != ids[j]).tolist())
                    if not diff:
                        raise ValueError("Identical inputs with contradictory labels")
                    clauses = [d for d in clauses if not diff <= d] + [diff]
                    log.append([list(subset),i,j,sorted(diff)])
                    break
            else:
                return [table.keys[k] for k in subset], log
    raise AssertionError("No consistent subtable")


def leaves(expr):
    if isinstance(expr,str):
        return {expr}
    return set.union(*(leaves(t) for t in expr[1:]))


def score(tree, table, means):
    cols, back = table.view(sorted(leaves(tree)))
    env = {k:v-means[k] for k,v in cols.items()}
    value = K.apply(tree, env, SimpleNamespace(mats={}), None).mean(axis=1)
    return value[back]


def cut(x,y):
    """Best fit threshold including tied values and constant decisions."""
    assert np.isfinite(x).all()
    ix = np.argsort(x,kind='stable')
    z = x[ix]
    ends = np.r_[0,np.flatnonzero(z[1:] != z[:-1])+1,len(z)]
    right = int(y.sum()) + np.r_[0,np.cumsum(1-2*y[ix].astype(int))][ends]
    values = np.stack((right,len(z)-right))
    rev,j = np.unravel_index(values.argmax(),values.shape)
    k = ends[j]
    t = np.nextafter(z[0],-np.inf) if k==0 else z[k-1]
    return float(t), bool(rev)


def predict(x, rule):
    return (x > rule[0]) ^ rule[1]


def grade(train,valid,y,v):
    rule = cut(train,y)
    return [int((predict(valid,rule)==v).sum()),int((predict(train,rule)==y).sum())],rule


def search(fit, valid, y, v, means, keys):
    # Local bindings preserve Kauri's proposal distribution without mutating Kauri.
    draw = FunctionType(K.proposals.__code__,dict(vars(K), LEAVES=keys,
                        UNARY=['center','positive','sign','square']))
    rng = np.random.default_rng(94084)
    ledger = []
    for i in range(2048):
        t = draw(rng,None,True)
        rank,rule = grade(score(t,fit,means),score(t,valid,means),y,v)
        ledger.append(dict(tree=t,rank=rank+[-K.size(t)],cut=rule,step=i))
    best = max(ledger,key=lambda q:q['rank'])
    return dict(best=best,reads=sorted(leaves(best['tree']))),ledger


def learn(train,valid,y,v):
    fit, val = Table(train),Table(valid)
    means = {k:np.mean(a,axis=0) for k,a in train.items()}
    keys, log = support(fit,y)
    policy, ledger = search(fit,val,y,v,means,keys)
    policy.update(support=keys,conflicts=log,means={k:means[k].tolist() for k in keys})
    return policy,ledger


def execute(policy, columns):
    assert sorted(columns)==policy['reads']
    x = score(policy['best']['tree'],Table(columns),policy['means'])
    return predict(x,policy['best']['cut'])
