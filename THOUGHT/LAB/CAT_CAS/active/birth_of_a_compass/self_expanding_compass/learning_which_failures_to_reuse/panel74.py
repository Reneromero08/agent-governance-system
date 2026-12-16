"""Configurations for the same finite world families as Reader 73.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from pathlib import Path
import sys
from random import Random
from functools import lru_cache
from hashlib import sha256
import json
import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"learning_what_to_preserve"
sys.path.insert(1,str(PREV))
from worlds73 import draw,keys
from matrix73 import Universe,deficits,bits
from menu73 import options,RACK

TRAIN = (4,8,9)
TEST = (12,16,18,25)
PRACTICE = 740106
SEED = 743189
GAINS = ("shared","split")
N = 16
LIMIT = 6


def stamp(x):
    return sha256(json.dumps(x,separators=(",",":"),sort_keys=True).encode()).hexdigest()


class Panel:
    def __init__(self,key,seed,ancestor,rule):
        self.key = key
        U = self.u = Universe(draw(*key,seed,ancestor))
        self.q = q = U.q
        moves,_ = options(U,"learned",rule)
        self.tables = [U.id]+[v for v in moves if v is not None]
        assert all(U.compatible(v) for v in self.tables)
        self.wires = sorted(U.arrays+([RACK] if U.world["fallback"] else []),
                            key=lambda w:(len(set(w)-set(U.first)),w))
        assert self.wires[0]==U.first
        self.members = [sum(1<<i for i,w in enumerate(self.wires) if j in w)
                        for j in range(len(U.bank))]
        self.all = (1<<len(self.wires))-1
        self.terms = []
        for flag,a,b,c in U.bank:
            loc = [int(U.t[(row[a]*q+row[b])*q+row[c]]) for row in U.fixed]
            self.terms.append((flag,loc))
        self.g = U.g.tolist()
        self.z = U.z.tolist()
        rng = Random(U.world["salt"]+741)
        self.offsets = [(0,0)]
        for i in range(1,len(self.tables)):
            o = rng.randrange(q)
            self.offsets.append((o,(o+rng.randrange(1,q))%q))
        self.form = lru_cache(maxsize=None)(self._form)
        self.columns = lru_cache(maxsize=None)(self._columns)

    def offset(self,index,mode,slot):
        return self.offsets[index][slot%2 if mode=="split" else 0]

    def _form(self,family):
        # The family id keeps motifs and relative drift, suppressing
        # only the simultaneous shift of the two drift coordinates.
        b,j = divmod(family,self.q)
        b,i = divmod(b,self.q)
        x,y,m = self.u.pairs[b]
        lines = []
        for flag,loc in self.terms:
            a,c = loc[x],loc[y]
            left,right = (i+a)%self.q,(j+c)%self.q
            if not flag:
                lines.append((0,0,0,a-c))
            else:
                lines.append((left,right,self.g[left]-self.g[right],
                              self.g[left]*a-self.g[right]*c))
        return 3-m,lines

    def _columns(self,index,mode):
        # A validation oracle independent of the learned features.
        # The last, fastest coordinate in the original masks is r.
        U = self.u
        cols = U.columns(self.tables[index],range(len(self.terms)))
        out = []
        for j,w in enumerate(cols):
            d = self.offset(index,mode,j)
            if d and self.terms[j][0]:
                raw = w.to_bytes((U.n+7)//8,"little")
                view = np.unpackbits(np.frombuffer(raw,dtype=np.uint8),bitorder="little",
                                     count=U.n).reshape(-1,self.q)
                shifted = np.roll(view,-d,axis=1)
                w = int.from_bytes(np.packbits(shifted,bitorder="little").tobytes(),"little")
            out.append(w)
        return out

    def fail(self,index,mode,wire):
        cols = self.columns(index,mode)
        return deficits((cols[j] for j in self.wires[wire]),self.u.single,self.u.double)

    def slate(self,mask):
        # Sample distinct phase families. Retain the original first
        # failure, then draw uniformly without repeating that family.
        first = next(bits(mask))
        chosen = {first//self.q:first}
        base = np.frombuffer(mask.to_bytes((mask.bit_length()+7)//8,"little"),dtype=np.uint8)
        hits = np.flatnonzero(np.unpackbits(base,bitorder="little"))
        ids = np.unique(hits//self.q)
        rng = Random(self.u.world["salt"]^first^len(hits))
        for fam in rng.sample(ids[1:].tolist(),min(LIMIT-1,len(ids)-1)):
            choices = hits[hits//self.q==fam]
            chosen[fam] = int(choices[rng.randrange(len(choices))])
        return list(chosen.values())

    def close(self):
        self.form.cache_clear()
        self.columns.cache_clear()
        self.u.cache.clear()
