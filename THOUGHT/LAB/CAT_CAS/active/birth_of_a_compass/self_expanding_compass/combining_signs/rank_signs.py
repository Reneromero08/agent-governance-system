"""Score all candidate questions in batches using the inherited native predictors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a diagnostic operation from the signs of three existing questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from itertools import combinations

import numpy as np

from sign_functions import SIMPLE,baseline,catalogue,check,expression,groups,ident,inputs
from bound_value import counts
from offer_order import propose_trial


def augmented(w,cols):
    # The additional pair gain is the split by the new question
    # inside each bin of the previous question. Matrix counts are
    # exact integers at these sizes, including the products.
    old = inputs(w)
    n = len(old)
    _,one,two = counts(w)
    widths = np.arange(n+1)
    old = np.vstack([np.zeros((1,len(w.roles)),dtype=np.uint8),old])
    check(len(w.roles)<=128,"Integer precision limit")
    blocks = []
    for names in ([0]*len(w.roles),[g for g,y in w.roles],w.roles):
        ids = {v:i for i,v in enumerate(sorted(set(names)))}
        key = np.array([ids[x] for x in names])
        masks = key+old*len(ids)
        cells = np.eye(2*len(ids),dtype=np.float32)[masks].transpose(1,0,2)
        matrix = np.ascontiguousarray(cells.reshape(len(key),-1))
        totals = matrix.sum(axis=0)
        part = []
        for batch in range(0,len(cols),1024):
            splits = cols[batch:batch+1024].astype(np.float32)@matrix
            split = splits*(totals-splits)
            part.append(split.reshape(len(split),len(widths),-1).sum(axis=2).astype(np.int64))
        blocks.append(np.vstack(part))
    values = np.stack(blocks,axis=2)
    values[:,1:] += np.asarray(one)
    return np.asarray(one),np.asarray(two),values[:,0],values[:,1:]


def predict(w,cols,active):
    one,two,new,attached = augmented(w,cols)
    rules = [expression(i) for i in active+[SIMPLE]]
    check(all(r[0]=="first" and not r[3] for r in rules),"Changed syntax")
    arms = sorted({tuple(x) for _,x,y,_ in rules})
    joint = sorted({tuple(y) for _,x,y,_ in rules})
    x,y = np.array(arms).T,np.array(joint).T
    h = np.argmax(one@x,axis=0)
    first = new@x >= (one@x).max(axis=0)
    left = np.full((len(one),len(joint)),-10**12,dtype=np.int64)
    for pair,value in zip(combinations(range(len(one)),2),two@y,strict=True):
        for j in pair:
            left[j] = np.maximum(left[j],value)
    pair_gain = attached@y
    attached_max = pair_gain.max(axis=1)
    best = np.maximum(left.max(axis=0),attached_max)
    def lost(rule):
        _,a,b,_ = rule
        i,j = arms.index(tuple(a)),joint.index(tuple(b))
        k = h[i]
        fixed = np.maximum(left[k,j],pair_gain[:,k,j])
        limited = np.where(first[:,i],attached_max[:,j],fixed)
        return limited<best[:,j]
    return np.sum([lost(rule) for rule in rules[:-1]],axis=0),lost(rules[-1]).astype(int)


class Candidates:
    def __init__(self,w,seed):
        self.w = w
        self.seed = seed
        self.active = baseline()[1]
        self.ids,self.cols = catalogue(w)
        # Deduplicate complementary columns only during scoring. Distinct
        # programs keep their own positions in the common shuffled pool.
        raw = np.packbits(self.cols^self.cols[:,:1],axis=1)
        _,ix,rev = np.unique(raw,axis=0,return_index=True,return_inverse=True)
        scores,gap = predict(w,self.cols[ix],self.active)
        self.score = scores[rev]
        self.gap = gap[rev]
        self.order = np.random.default_rng(seed+500000).permutation(len(self.ids))
        self.bill = dict(offers=len(self.ids),columns=len(ix),groups=len(groups()),
                         single=len(ix),joint=len(ix)*len(w.decks))

    def take(self,ix,kind="learned"):
        check(len(ix)>0,"Missing group")
        values = self.gap if kind=="gap" else self.score
        at = ix[0] if kind=="first" else ix[np.argmax(values[ix])]
        return dict(action=self.ids[at].tolist(),options=len(ix),votes=int(self.score[at]),
                    simple=int(self.gap[at]))

    def family(self,selected):
        return self.order[np.isin(self.ids[self.order,0],selected)]

    def choose(self,selected):
        ix = self.family(selected)
        random = np.random.default_rng(self.seed+600000).permutation(len(self.ids))[:len(ix)]
        triple = self.order[self.ids[self.order,1]==105]
        # 105 and 150 are complements, representing three-way parity.
        return dict(learned=self.take(ix),random=self.take(random),unranked=self.take(ix,"first"),
                    simple=self.take(ix,"gap"),triple=self.take(triple),full=self.take(self.order),
                    parent=propose_trial(self.w,self.seed,self.active)["picks"]["learned"])
