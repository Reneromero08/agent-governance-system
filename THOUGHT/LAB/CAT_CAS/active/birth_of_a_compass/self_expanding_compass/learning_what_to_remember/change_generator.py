"""Apply a learned rule for handing control to another inherited question generator.

FRAME: bridge
CONSTRUCTION INPUTS: protected reader 28, candidate procedures from 29, public family and budget
VERIFICATION INPUTS: alternative paths, independently assessed guarantees and retained effects
CARRIER: catalytic_tape
REPRO: python -B run_authority.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when changing question generators preserves a guarantee
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied arithmetic and strategy language with two inversions
"""
from evidence import check
from build_query import live,update
from preimage_search import Driver
from induce_authority import permission


def choice(m,state,k,rule):
    def charge(metric,h):
        check(metric==1,'Unverified measurement')
        return m.price(state,h)
    present = bool(live(state)&m.small)
    if not permission(rule[:5],present,charge,k):
        return 0
    return rule[6+int(present)]


class Switch:
    def __init__(self,reader,m,rule,k,cache=None):
        self.m,self.rule = m,rule
        self.initial = choice(m,m.start,k,rule)
        self.cache = cache
        self.menu = [[0]*4,reader[29][:4],reader[29][8:12],[15,0,0,0],[6,0,0,0]]
        self.reader = reader
        self.cost = [0]*7
        self.counts = [0]*4
        self.trace = []

    def query(self,state,used,k):
        action = choice(self.m,state,k,self.rule) if self.rule[5] else self.initial
        key = (state,tuple(sorted(used)),k,action) if self.cache is not None else None
        if self.cache is not None and key in self.cache:
            q,work,counts = self.cache[key]
        else:
            driver = Driver(self.reader,self.m,self.menu[action]*3,k)
            q = driver.query(state,used,k)
            work,counts = driver.policy.work,driver.counts
            if self.cache is not None:
                self.cache[key] = q,work,counts
        self.trace.append(action)
        self.cost = [x+y for x,y in zip(self.cost,work,strict=True)]
        self.counts = [x+y for x,y in zip(self.counts,counts,strict=True)]
        return q

    def act(self,used,k,read):
        check(self.cache is None,'Virtual cache in deployment')
        state = self.m.start
        while k and not self.m.answer(state):
            q = self.query(state,used,k)
            col = self.m.column(q)
            state = update(state,col if read(q) else ~col)
            check(live(state),'Empty belief')
            used = used|{q}
            k -= 1
        check(self.cost[1]<=6*self.cost[4],'Completion cap')
        return self.m.answer(state),self.cost,self.m.rows(state)
