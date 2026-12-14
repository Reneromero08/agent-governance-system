"""Synthesize a small question menu from the cells of an anchor projection.

FRAME: bridge
CONSTRUCTION INPUTS: live family, induced anchor and order instructions, prior question scorer
VERIFICATION INPUTS: independent literal simulation, reverse rank checks and paid paths
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors
"""
from random import Random
from itertools import product
from evidence import check
from build_query import Search,order,live,update
from preimage_search import Driver


def projection(m,state,mode):
    if mode==2:
        return 3
    if mode==3:
        return (1<<(m.n-1))|(1<<(m.n-2))
    for layer in (state if mode==0 else state[::-1]):
        active = layer&m.small
        if active:
            return m.names[((active&-active).bit_length()-1)//4]
    raise ValueError('Missing pivot')


def edge(base,free,blocked,orientation):
    # First unused completion in one of the two possible rank orders.
    # Only excluded ranks can postpone the first legal one.
    q = base
    # Descend the trie of blocked ranks. Size 2^h is a number,
    # never an allocated table.
    for h,j in reversed(list(enumerate(free))):
        side = [t for t in blocked if (t>>j&1)==orientation]
        z = orientation if len(side)<1<<h else 1-orientation
        if z:
            q |= 1<<j
        blocked = side if z==orientation else [t for t in blocked if (t>>j&1)==z]
    return q


def menu(m,state,used,program):
    mode,style,direction = program
    focus = projection(m,state,mode)
    fixed = [j for j in range(m.n) if focus>>j&1]
    free = [j for j in order(m,state,style) if not (focus>>j&1)]
    denied = set(used)|{0,m.full}
    check(1<=len(fixed)<=2,'Invalid projection')
    questions = set()
    for code in product((0,1),repeat=len(fixed)):
        base = sum(x<<j for j,x in zip(fixed,code,strict=True))
        blocked = [q for q in denied if q&focus==base]
        if len(blocked)==1<<len(free):
            continue
        for side in ((0,),(1,),(0,1))[direction]:
            questions.add(edge(base,free,blocked,side))
    check(0<len(questions)<=8 and questions.isdisjoint(denied),'Invalid query')
    return sorted(questions)


class Local:
    def __init__(self,reader,m,program,k,random=False):
        self.m,self.code,self.random = m,program,random
        self.after = Driver(reader,m,reader[29][8:12]*3,k)
        self.policy = Search(m,reader[27],'control')
        self.counts = [0,0]

    def query(self,state,used,k):
        m = self.m
        if not live(state)&m.small:
            return self.after.query(state,used,k)
        qs = menu(m,state,used,self.code)
        if self.random:
            rng = Random(1270077+m.n*17+sum(used)*193+k*551)
            shuffled = set()
            while len(shuffled)<len(qs):
                q = rng.randrange(1,m.full)
                if q not in used:
                    shuffled.add(q)
            qs = sorted(shuffled)
        self.counts[0] += 1
        self.counts[1] += len(qs)
        return self.policy.ask(state,used,k,control=qs)

    def work(self):
        a,b = self.policy.work,self.after.policy.work
        check(self.counts==[a[4],a[1]] and a[1]<=8*a[4],'Menu overrun')
        return [a[4]+b[4],a[0]+b[0],a[1]+b[1],self.after.counts[1]]

    def act(self,used,k,ask):
        m = self.m
        state = m.start
        while k and not m.answer(state):
            q = self.query(state,used,k)
            col = m.column(q)
            state = update(state,col if ask(q) else ~col)
            check(live(state),'Lost state')
            used = used|{q}
            k -= 1
        return m.answer(state),m.rows(state)
