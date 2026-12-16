"""Local pair comparisons with no error samples omitted by the grader.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
import numpy as np
from itertools import combinations
from random import Random


def mask(bits):
    return int.from_bytes(np.packbits(bits,bitorder="little").tobytes(),"little")


def bits(n):
    while n:
        low = n & -n
        yield low.bit_length()-1
        n ^= low


def sample(n,limit,rng):
    if n.bit_count()<=limit:
        return n
    b = np.frombuffer(n.to_bytes((n.bit_length()+7)//8,"little"),dtype=np.uint8)
    pos = np.flatnonzero(np.unpackbits(b,bitorder="little")).tolist()
    return sum(1<<i for i in rng.sample(pos,limit))


def deficits(v,need1,need2):
    # >=1 and >=2 detections across distinct contacts.
    once = twice = 0
    for m in v:
        twice |= once & m
        once |= m
    return (need1 & ~once) | (need2 & ~twice)


class Universe:
    def __init__(self,world):
        self.world = world
        task = world["task"]
        self.q = q = task["q"]
        x = task["x"]
        bases = x[::q]
        assert all([(v+h)%q for v in a]==x[j*q+h]
                   for j,a in enumerate(bases) for h in range(q))
        assert all(sum(v!=0 for v in a)<=2 for a in bases)
        # Backgrounds unequal after drift differ on >=4 raw sites.
        # For a fixed motif the uniform test and >=3 revised contacts suffice.
        self.pairs = [(i,j,sum(x!=y for x,y in zip(a,b,strict=True)))
                      for (i,a),(j,b) in combinations(enumerate(bases),2)
                      if sum(x!=y for x,y in zip(a,b,strict=True))<=2]
        self.n = q**3*len(self.pairs)
        self.all = (1<<self.n)-1
        block = (1<<q**3)-1
        self.double = sum(block<<(i*q**3) for i,(_,_,w) in enumerate(self.pairs) if w==1)
        self.single = self.all^self.double
        self.g = np.array(world["device"][1],dtype=np.int32)
        self.z = np.array(world["device"][2],dtype=np.int32)
        self.h = np.arange(q,dtype=np.int32)
        self.fixed = np.array(bases,dtype=np.int32)
        self.left,self.right,_ = np.array(self.pairs).T
        self.t = np.array(task["t"],dtype=np.int32)
        self.cache = {}
        self.bank = world["bank"]
        if world["fallback"]:
            self.bank = self.bank+world["fallback"]
        self.id = tuple(range(q))
        # Install the best historical wiring for a unit intercept map
        # and zero drift. No new calibration enters that decision.
        self.arrays = [w for w in combinations(range(12),6)
                       if sum(self.bank[i][0] for i in w)>=3]
        self.g,self.z,live = self.g*0,self.h,(self.g,self.z)
        c = self.columns(self.id,range(12))
        self.history,self.first = min((deficits((c[i] for i in w),self.single,self.double)
                                      .bit_count(),w) for w in self.arrays)
        self.g,self.z = live
        self.cache = {}
        self.uniform = {}
        self.orig = self.columns(self.id,self.first)
        self.failed = deficits(self.orig,self.single,self.double)
        once = twice = thrice = 0
        for m in self.orig:
            thrice |= twice&m
            twice |= once&m
            once |= m
        self.tight = (self.single&once&~twice)|(self.double&twice&~thrice)
        self.slack = self.all^(self.tight|self.failed)

    def columns(self,pi,ids):
        q = self.q
        z = self.z[list(pi)]
        columns = []
        for k in ids:
            flag,i,j,l = self.bank[k]
            key = (pi if flag else None,k)
            if key not in self.cache:
                a,b,c = self.fixed[:,[i,j,l]].T
                delta = self.t[(a*q+b)*q+c]
                r = (delta[:,None,None]+self.h[None,None,:])%q
                if flag:
                    t = (delta[:,None,None]+self.h[None,:,None])%q
                    y = (z[t]+self.g[t]*r)%q
                else:
                    y = np.broadcast_to(r,(len(delta),q,q))
                self.cache[key] = mask(y[self.left,:,None,:]!=y[self.right,None,:,:])
            columns.append(self.cache[key])
        return columns

    def compatible(self,pi):
        if pi not in self.uniform:
            tab = (self.z[list(pi),None]+self.g[:,None]*self.h)%self.q
            self.uniform[pi] = bool(np.all(np.diff(np.sort(tab,axis=0),axis=0)))
        return self.uniform[pi]

    def losses(self,pi,wires):
        if not self.compatible(pi) or sum(self.bank[i][0] for i in wires)<3:
            return None
        return deficits(self.columns(pi,wires),self.single,self.double)

    def views(self,seed):
        rng = Random(seed)
        return [sample(pop,n,rng) for pop,n in
                zip((self.failed,self.tight,self.slack),(32,32,16),strict=True)]

    def absolute(self,index):
        b,r = divmod(index,self.q)
        b,j = divmod(b,self.q)
        b,i = divmod(b,self.q)
        a,c,_ = self.pairs[b]
        return [a*self.q+i,(r-i)%self.q,c*self.q+j,(r-j)%self.q]
