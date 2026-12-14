"""A bank of switches, several context readings, one output and a separate old vote.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_bundles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use an old replacement rule to construct a higher-order sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated switch banks and anonymous functional relations
"""
from random import Random
from itertools import product
from evidence import ident,check
from meter import World
from sensor_switch import refines


class Rig:
    def __init__(self,n,q,depth,seed,live,couple,style):
        rng = Random(seed)
        self.n,self.q,self.depth,self.live,self.couple = n,q,depth,live,tuple(couple)
        self.style = style
        self.link = {j:min(couple) if j in couple else j for j in range(n)}
        self.classes = sorted(set(self.link.values()))
        count = len(self.classes)+depth+1
        base = (0,)*count
        # A common base and isolated unit changes. All switches, context
        # sources and the historical vote are represented, including twins.
        cases = [base]+[base[:i]+(1,)+base[i+1:] for i in range(count)]
        cases += [tuple(rng.randrange(q) for _ in base) for _ in range(n)]
        rng.shuffle(cases)
        self.rows = []
        for x in cases:
            line = dict(zip(self.classes,x[:len(self.classes)],strict=True))
            switches = tuple(line[self.link[j]] for j in range(n))
            context = x[-depth-1:-1]
            self.rows.append(switches+context+(self.read(switches,context),x[-1]))
        # Permute report labels independently. No raw column leaves this box.
        raw = list(zip(*self.rows,strict=True))
        self.columns = []
        for col in raw:
            labels = rng.sample(range(11,1000),q)
            self.columns.append([labels[v] for v in col])
        self.stamp = ident(self.columns)

    def read(self,switches,context):
        # The physical control is set at assembly. Queries make no use of
        # this setting. All responses are taken from the passive record.
        items = [switches[self.live],*context]
        if self.style=='sum':
            return sum(items)%self.q
        if self.style=='max':
            return max(items)
        check(self.style=='square','Unknown combination')
        return sum(x*x for x in items)%self.q

    def intervene(self):
        zeros = [0]*self.n
        context = [0]*self.depth
        # After calibration the mechanical link is disengaged.
        before = self.read(zeros,context)
        return [i for i in range(self.n)
                if self.read(zeros[:i]+[1]+zeros[i+1:],context)!=before]


def prior_book(rig):
    # Both old roles have the same reports here. Account for all ordered
    # choices of actions and all ordered comparisons across the two roles.
    cols = rig.columns
    vote = [x[-1] for x in rig.rows]
    w = World(cols,vote)
    success = [int(w.review(i,j)) for i,j in product(range(w.n),repeat=2)]
    relation = [int(refines(a,b)) for a,b in product(cols,repeat=2)]
    return dict(task=ident(success),comparison=ident(relation),questions=5*w.n*w.n)
