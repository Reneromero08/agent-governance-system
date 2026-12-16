"""Case owner. Complete turns, sparse calibration and anonymous aligned readings.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
"""
from random import Random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_which_failures_to_reuse"
sys.path.insert(1,str(PARENT))
from panel74 import stamp
from reader72 import calibrate


def cases(seed):
    deck = [(p,e,n,tie,kind,i)
            for p,e in [(2,3),(3,2),(2,4),(5,2)]
            for n in (4,5,6,7,9,12)
            for tie in (False,True)
            for kind in ("unit","mixed")
            for i in range(2)]
    deck += [(p,e,n,False,"scale",0)
             for p,e in [(3,3),(2,5),(2,6)] for n in (24,48,96,192,384)]
    deck += [(2,3,n,False,"blind",0) for n in (4,5,6,7,9,12)]
    Random(seed).shuffle(deck)
    return deck


def practice():
    # Labels are physical co-motion and disjointness of tiny error balls.
    rng = Random(750024)
    pairs = []
    for q in (3,4,5):
        for j in range(48):
            x,y = (rng.sample(range(q),q) for _ in range(2))
            a = rng.randrange(q)
            b = a if j%2 else (a+rng.randrange(1,q))%q
            rows = [(x[h],y[(h+a)%q]) for h in range(q)]
            h = rng.randrange(q)
            rows.append((x[h],y[(h+b)%q]))
            rng.shuffle(rows)
            pairs.append([q,*map(list,zip(*rows)),int(a==b)])
    def ball(word):
        return {word}|{word^(1<<k) for k in range(8)}
    tiny = []
    for m in range(3):
        for n in range(5):
            a = (1<<m)-1
            b = ((1<<n)-1)<<3
            tiny.append([m,n,int(ball(0).isdisjoint(ball(a|b)))])
    return [pairs,tiny]


class Lab:
    def __init__(self,key,seed,program):
        p,e,n,tie,kind,i = key
        self.q = q = p**e
        self.kind = kind
        self.n = n
        self.p = p
        self.width = n+4
        self.seed = int(stamp([seed,key])[:16],16)
        rng = Random(self.seed)
        # Deliberately remove the privileged origin, site order and
        # any marginal distinction between reference and variable sites.
        perm = rng.sample(range(self.width),self.width)
        baseline = [rng.randrange(q) for _ in perm]
        masks = [(4,5,6,7)] if tie else []
        masks += [(j,) for j in range(8 if tie else 4,self.width)]
        delta = [rng.randrange(1,q) for _ in masks]
        X = [baseline[:]]
        for indices in [(j,) for j in range(len(masks))]+[
                (j,j+1) for j in range(0,len(masks)-1,2) if kind!="scale"]:
            row = baseline[:]
            for j in indices:
                for k in masks[j]:
                    row[k] = (row[k]+delta[j])%q
            X.append(row)
        self.x = [[row[k] for k in perm] for row in X]
        self.m = len(X)
        base = rng.randrange(q)
        self.g = [(base+p*t)%q for t in rng.sample(range(q),q)]
        ans = calibrate(p,e,program[:3],program[3:],lambda i:(0,self.g[i]))
        assert ans["kind"]=="build" and ans["paid"]==2*q
        self.z = ans["program"]
        if kind=="mixed":
            self.v = [0]+[rng.randrange(q) for _ in range(q*q-1)]
        else:
            # Nonlinear translation-covariant gate, a unit in each input.
            self.v = [(u-v+p*u*v)%q for u in range(q) for v in range(q)]
            if kind=="blind":
                self.v = [0]*(q*q)

    def turn(self,full=False,again=False):
        q = self.q
        rng = Random(self.seed+110)
        main = rng.randrange(self.m)
        rows = []
        for j,x in enumerate(self.x):
            for h in (range(q) if full or j==main else [rng.randrange(q)]):
                rows.append([(v+h)%q for v in x])
        return self.scramble(rows,20+int(again))

    def scramble(self,rows,salt):
        rng = Random(self.seed+salt)
        names = [rng.sample(range(self.q),self.q) for _ in range(self.width)]
        view = [[names[i][v] for i,v in enumerate(x)] for x in rows]
        rng.shuffle(view)
        return view

    def align(self,site):
        # One paid filter request. Return one row from each orbit with
        # the same symbol on 'site'. No physical symbol is disclosed.
        q = self.q
        b = Random(self.seed+44).randrange(q)
        data = [[(v+b-x[site])%q for v in x] for x in self.x]
        Random(self.seed+17).shuffle(data)
        self.slice = data
        # Preserve row order between this view and local gate replies.
        rng = Random(self.seed+37)
        names = [rng.sample(range(q),q) for _ in range(self.width)]
        return [[names[i][v] for i,v in enumerate(x)] for x in data]

    def read(self,row,s):
        x,y,z = (row[i] for i in s)
        q = self.q
        return (x+self.v[((y-x)%q)*q+(z-x)%q])%q

    def reply(self,triple,indices):
        # Return equality names for the actual projected input tuples.
        labels = {}
        out = []
        for i in indices:
            row = self.slice[i]
            v = self.read(row,triple)
            out.append(labels.setdefault(v,len(labels)))
        return out
