"""Ask questions from simulated rival programs, without a target function.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_active_reads.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, choose observations from unresolved program behavior
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from functools import lru_cache
import numpy as np

from byte_examples import grid
from byte_induction import BASE,run
from repair_tasks import libraries


def menu():
    return np.vstack([grid(5),np.random.default_rng(120240).integers(1,255,(96,5),dtype=np.int16)])


def simulate(x):
    ops = [BASE,*libraries()]

    @lru_cache(None)
    def trees(mask):
        if mask.bit_count()==1:
            i = mask.bit_length()-1
            return [('abcde'[i],x[:,i])]
        out = []
        for u in range(1,mask):
            if u & mask != u:
                continue
            v = mask^u
            for op in (ops if u<v else ops[:1]):
                for a,l in trees(u):
                    for b,r in trees(v):
                        code = op.translate(str.maketrans({'a':a,'b':b}))
                        out.append((code,run(op,(l,r))))
        return out
    all_rows = trees(31)
    assert len(all_rows)==26880
    groups = {}
    for code,z in all_rows:
        groups.setdefault(z.astype(np.uint8).tobytes(),[]).append(code)
    matrix = np.frombuffer(b''.join(groups),dtype=np.uint8).reshape(-1,len(x))
    trees.cache_clear()
    return matrix,list(groups.values())


def bits(n,counts):
    # A sorted multiplicity vector makes the tie rule invariant to renaming.
    c = np.sort(counts[counts>0]).astype(float)
    return round(float(np.log2(n)-c.dot(np.log2(c))/n),10)


def design(m):
    prefix = np.zeros(len(m),dtype=np.int64)
    path = []
    for _ in range(8):
        def entropy(q):
            c = np.unique(256*prefix+m[:,q],return_counts=True)[1]
            return bits(len(m),c)
        q = max((i for i in range(m.shape[1]) if i not in path),key=entropy)
        path.append(q)
        prefix = np.unique(256*prefix+m[:,q],return_inverse=True)[1].reshape(-1)
    return path


def coverage(z,values,counts):
    # Distinct simulated rows make every pair separable. Constant columns
    # include all bought questions, so testing them cannot inflate coverage.
    total = 0
    ids = values.argsort()
    start = 0
    for size in counts[counts>0].tolist():
        if size<=2:
            total += size
        elif size<=256:
            ordered = np.sort(z[ids[start:start+size]],axis=0)
            if (ordered[1:]!=ordered[:-1]).all(axis=0).any():
                total += size
        start += size
    return total


class Observer:
    def __init__(self,m):
        self.m = m
        self.cache = {}

    def choose(self,ids,used,rule):
        key = (rule,ids.tobytes(),tuple(sorted(used)))
        if key in self.cache:
            return self.cache[key]
        z = self.m[ids]
        def score(q):
            a = z[:,q]
            counts = np.bincount(a,minlength=256)
            h = bits(len(z),counts)
            if rule=='live':
                rank = coverage(z,a,counts)
            elif rule=='minimax':
                rank = -int(counts.max())
            elif rule=='collision':
                rank = -int(counts@counts)
            else:
                assert rule=='entropy'
                rank = 0
            return rank,h
        q = max((i for i in range(z.shape[1]) if i not in used),key=score)
        self.cache[key] = q
        return q

    def learn(self,read,rule,path=()):
        ids = np.arange(len(self.m))
        history = []
        used = set()
        for i in range(8):
            if len(ids)==1:
                break
            if rule in ('donor','static','random') or (rule=='swap' and i==1 and len(path)>1):
                q = path[i]
            else:
                q = self.choose(ids,used,'live' if rule=='swap' else rule)
            assert q not in used
            used.add(q)
            y = read(q)
            ids = ids[self.m[ids,q]==y]
            assert len(ids)
            history.append([q,y,len(ids)])
        return dict(trace=history,answer=int(ids[0]) if len(ids)==1 else None)
