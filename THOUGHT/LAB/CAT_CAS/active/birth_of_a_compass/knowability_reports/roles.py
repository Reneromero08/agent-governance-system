"""Induce a finite operation on roles. Generate new controls from it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_roles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generative role transfer and limits of free experimentation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments and a worst-case theorem
"""
from itertools import product
from access import run
from growth import mix, readout


def fit(tables,reverse=False):
    counts = [[0,0] for _ in range(4)]
    for table,stocks in tables:
        known = {stocks[0]}
        while True:
            additions = {table[x][y] for x in known for y in known|set(stocks)}-known
            if not additions:
                break
            known |= additions
        # Only measured roles for available preparations and their products.
        for x,y in product(known|set(stocks),repeat=2):
            a,b = int(x in known),int(y in known)
            index = 2*b+a if reverse else 2*a+b
            counts[index][int(table[x][y] in known)] += 1
    fits = [bits for bits in product(range(2),repeat=4)
            if all(not counts[i][1-b] for i,b in enumerate(bits))]
    return dict(counts=counts,fits=fits)


def produce(leaves,bits,limit):
    # Layer zero includes all named atoms. Only the unresolved role
    # licenses a new experiment. Successful matches require real readings.
    layers = [leaves]
    considered = 0
    for size in range(1,limit+1):
        layer = []
        for left in range(size):
            for (p,x),(q,y) in product(layers[left],layers[size-1-left]):
                considered += 1
                b = 0 if bits is None else bits[2*x+y]
                if not b:
                    layer.append((mix(p,q),b))
        layers.append(layer)
    return [p for layer in layers[1:] for p,_ in layer],considered


class Session:
    def __init__(self,lab):
        self.lab = lab
        self.queries = {}
        self.ops = 0
        self.reused = 0

    def read(self,c,q):
        if (c,q) not in self.queries:
            cost = 2*q.count('+')
            if cost>256 or len(self.queries)>=25000 or self.ops+cost>2000000:
                from growth import Limit
                raise Limit
            self.queries[c,q] = self.lab.read(c,q)
            self.ops += cost
        else:
            self.reused += 1
        return self.queries[c,q]

    def buy(self,c):
        self.lab.buy(c)


def explore(lab,stocks,transport,bits,limit=2,blocked=lambda p:False):
    session = Session(lab)
    bank = []
    tried = set()
    rounds = []
    examined = 0
    size = 0
    while True:
        r = run(session,stocks,transport,bank,'withhold',blocked)
        if r['status']!='open':
            break
        if len(r['steps'])==size:
            r = run(session,stocks,transport,bank,'defer',blocked)
            break
        size = len(r['steps'])
        atoms = [(row['sample'],1) for row in r['steps']]
        for x in stocks:
            if not any(session.queries[c,readout(p,x)] for c,p in
                       (row['probe'] for row in r['steps'])):
                atoms.append((x,0))
        menu,count = produce(atoms,bits,limit)
        examined += count
        fresh = [q for q in menu if q not in tried]
        rounds.append((atoms,len(fresh)))
        tried.update(fresh)
        bank.extend(fresh)
        if not fresh:
            r = run(session,stocks,transport,bank,'defer',blocked)
            break
    r.update(rounds=rounds,generated=len(bank),examined=examined,reused=session.reused,
             reads=len(session.queries),operations=session.ops,
             query_bytes=sum(1+len(q) for _,q in session.queries))
    return r
