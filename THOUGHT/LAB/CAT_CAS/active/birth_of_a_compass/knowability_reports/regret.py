"""Learn from experiments we did not conduct. Only the read and buy ports are live.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_regret.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning the stopping point from reconstructed worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments with priced references
"""
from hashlib import sha256

from access import run
from roles import Session,produce
from growth import readout


class Imagined:
    def __init__(self,m,stocks,reverse):
        table = m['table']
        label = lambda i: len(table)-1-i if reverse else i
        self.table = [[None]*len(table) for _ in table]
        for i,row in enumerate(table):
            for j,x in enumerate(row):
                self.table[label(i)][label(j)] = label(x)
        self.atoms = dict(zip(stocks,map(label,m['stocks'])))
        self.values = dict(self.atoms)
        self.answers = {}
        self.visits = self.lookups = 0

    def reset(self):
        self.active = ['a']
        self.digest = sha256()
        return self

    def buy(self,c):
        assert c not in self.active
        self.active.append(c)
        self.digest.update(('@'+c).encode())

    def read(self,c,q):
        assert c in self.active
        self.visits += 1
        if (c,q) not in self.answers:
            stack = []
            for k in reversed(q):
                self.lookups += 1
                if k!='+':
                    stack.append(k)
                else:
                    a,b = stack.pop(),stack.pop()
                    s = '+'+a+b
                    if s not in self.values:
                        self.values[s] = self.table[self.values[a]][self.values[b]]
                    stack.append(s)
            assert stack==[q]
            self.answers[c,q] = int(self.values[q]==self.atoms[c])
        bit = self.answers[c,q]
        self.digest.update((c+q+str(bit)).encode())
        return bit

    def meter(self):
        return [len(self.values)-len(self.atoms),len(self.answers),self.visits,
                self.lookups,sum(map(len,self.values))+sum(len(q)+1 for _,q in self.answers)]


def physical(r):
    return [r['reads'],r['operations'],len(r['activated'])-1,r['query_bytes']]


class Student:
    def __init__(self,law,bits,pool=False,reverse=False):
        self.law,self.bits = law,bits
        self.pool,self.reverse = pool,reverse
        self.history = {}

    def enter(self,lab,stocks,price):
        live = Session(lab)
        r = run(live,stocks,self.law,policy='withhold')
        info = dict(key=[],menu=[],choice=0,replay=[],meter=[0]*5,reused=0)
        if r['status']=='open':
            leaves = [(x,int(any(live.queries[c,readout(p,x)]
                      for c,p in (s['probe'] for s in r['steps'])))) for x in stocks]
            menu,_ = produce(leaves,self.bits,1)
            context = (len(r['steps']),sum(1-v for _,v in leaves))
            rows = self.history.setdefault(() if self.pool else context,
                                           [[0,0] for _ in range(7)])
            choice = min(range(7),key=lambda i:rows[i][0]+price*rows[i][1])
            info.update(key=context,menu=menu,choice=choice)
            r = run(live,stocks,self.law,menu[:choice])
            info['reused'] = live.reused
            assert r['reads']==len(live.queries) and r['operations']==live.ops
            if r['model']:
                virtual = Imagined(r['model'],stocks,self.reverse)
                for i in range(len(menu)+1):
                    alt = run(virtual.reset(),stocks,self.law,menu[:i])
                    assert alt['status']=='certified'
                    info['replay'].append([physical(alt),virtual.digest.hexdigest()])
                info['meter'] = virtual.meter()
                for i,row in enumerate(rows):
                    cost,_ = info['replay'][min(i,len(menu))]
                    row[0] += cost[0]+cost[1]
                    row[1] += cost[2]
        info['cells'] = 14*len(self.history)
        return r,info
