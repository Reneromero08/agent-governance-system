"""A field program chooses one shared experiment. No access to the original model or tapes.

FRAME: readout
OFF-FRAME: identify conflicting native tape returns at a fixed promoted model
CARRIER: catalytic_tape
REPRO: bash afterimage.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a successful return to generate an experiment on missing information
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model handoff, supplied experiment interface and local derivatives
"""
from itertools import combinations_with_replacement
import numpy as np

FIXED = ('uniform','corner','extreme','direct','margin','norm','prefix')
PREFIX = ('z','q','active','dst','input','column')
MEMORY = ('covered','motion','last')
EPS = 1.e-12


def language(n):
    yield from ((0,i,i) for i in range(n))
    for i,j in combinations_with_replacement(range(n),2):
        for op in range(1,6):
            yield op,i,j


def field(regs,expr):
    op,i,j = expr
    a,b = regs[i],regs[j]
    if op==0:
        return a
    if op==1:
        return a+b
    if op==2:
        return a-b
    if op==3:
        return a*b
    if op==4:
        return a/np.maximum(np.abs(b),EPS)
    if op!=5:
        raise ValueError('unknown operation')
    return b/np.maximum(np.abs(a),EPS)


def name(expr,keys):
    op,i,j = expr
    a,b = keys[i],keys[j]
    return [a,a+' + '+b,a+' - '+b,a+' * '+b,a+' / abs('+b+')',b+' / abs('+a+')'][op]


class Experiment:
    def __init__(self,columns,jac,level,control='normal'):
        self.j = jac
        self.control = control
        self.n = len(columns['z'])
        self.covered = np.zeros(self.n,dtype=bool)
        self.last = self.motion = np.zeros_like(columns['z'])
        keys = list(PREFIX)
        if level>=1:
            keys += ['r','score']
        if level==2:
            keys += ['leaf'+str(i) for i in range(4)]
        keys += ['l1','l2','one']
        self.keys = keys + list(MEMORY)
        self.values = [columns[k] for k in keys]
        self.z,self.q = self.values[:2]
        self.norm = columns['l2']
        self.dist = np.maximum(.5-np.abs(self.z-self.q),EPS)
        self.sgn = np.sign(self.z-self.q)

    def registers(self):
        past = (np.broadcast_to(self.covered[:,None],self.z.shape).astype(float),
                self.motion,self.last)
        if self.control=='reset':
            past = [np.zeros_like(self.z)]*3
        if self.control=='rotate':
            past = [np.roll(x,1,axis=0) for x in past]
        return self.values+list(past)

    def proxy(self,actions):
        # One column per proposed experiment. No native authors in this simulator.
        pred = (self.j@actions).reshape(*self.z.shape,-1)
        change = np.rint(self.z[:,:,None]+pred)!=self.q[:,:,None]
        change[self.covered] = False
        return np.stack([change.any(axis=1).sum(axis=0),change.sum(axis=(0,1))],axis=1)

    def imagine(self,programs):
        regs = self.registers()
        out = []
        for start in range(0,len(programs),128):
            features = np.stack([field(regs,e).ravel() for e in programs[start:start+128]])
            actions = np.sign(features@self.j)
            out.append(self.proxy(actions.T))
        return np.vstack(out)

    def propose(self,expr):
        weights = field(self.registers(),expr)
        if not np.isfinite(weights).all():
            raise ArithmeticError('nonfinite proposal')
        return np.sign(weights.ravel()@self.j),weights

    def observe(self,direction,weights,changed):
        self.covered |= changed
        self.motion = (self.j@direction).reshape(self.z.shape)
        self.last = weights

    def fixed(self,rule,turn,rng):
        n = self.j.shape[1]
        if rule=='uniform':
            return rng.uniform(-1,1,size=n)
        if rule=='corner':
            return rng.choice([-1.,1.],size=n)
        if rule=='extreme':
            return np.full(n,(-1.)**turn)
        if rule in ('margin','norm'):
            scale = self.norm if rule=='norm' else 1.
            weights = self.sgn/self.dist/np.maximum(scale,EPS)
            weights[self.covered] = 0.
            return np.sign(weights.ravel()@self.j)
        use = (~self.covered[:,None]) & (self.norm>0) & (self.sgn!=0)
        ids = np.flatnonzero(use)
        if not len(ids):
            return np.zeros(n)
        relative = (self.dist/np.maximum(self.norm,EPS)).ravel()
        ids = ids[np.argsort(relative[ids],kind='stable')[:32]]
        g = self.j[ids]*(self.sgn/self.norm.clip(min=EPS)).ravel()[ids,None]
        if rule=='direct':
            return np.sign(g[0])
        if rule!='prefix':
            raise ValueError(rule)
        dirs = np.sign(g.cumsum(axis=0))
        return dirs[winner(self.proxy(dirs.T))]


def winner(scores):
    return max(range(len(scores)),key=lambda i:tuple(scores[i]))
