"""Use the survivor volume to bound the work of checking alternative policies.

FRAME: bridge
CONSTRUCTION INPUTS: learned machines, proposal procedures, a live family and public history
VERIFICATION INPUTS: independent literal path grading, measurements and union certificates
CARRIER: catalytic_tape
REPRO: python -B run_union.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, combine independent generators by searching for counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three supplied proposal procedures and a bounded two-error game
"""
from evidence import check,digest
from build_query import Search,update,live
from preimage_search import Driver
from change_generator import choice
from capacity_grammar import prices
from horizon_devices import load_outside,FOREIGN

WAVE = '36109ed83700ed9fab201f08292c4b62b98b8c6cf4429a5fcde12808f943ffe3'


def external():
    owner,_ = load_outside()
    src = FOREIGN/'compass_invariant_to_generator.py'
    check(digest(src.read_bytes())==WAVE,'Changed support generator')
    import compass_invariant_to_generator as wave
    check(str(src)==wave.__file__,'Wrong generator')
    return owner,wave


def volume(m,state,k):
    return sum(w*(x&m.small).bit_count()
               for w,x in zip(prices(m.rec,k)[1:],state,strict=True))


class Strategy:
    def __init__(self,reader,wave,m,arm,k):
        self.m,self.arm,self.reader = m,arm,reader
        self.other = Driver(reader,m,reader[29][8:12]*3,k)
        self.proposer = wave.CapacitySynthGenerator(m.n) if arm==2 else None
        code = list(reader[27])
        if arm==1:
            code[4] *= 2
        self.search = Search(m,code)

    def query(self,state,used,k):
        if choice(self.m,state,k,self.reader[30]):
            return self.other.query(state,used,k)
        if self.proposer:
            return self.proposer.generate(self.m.rows(state),used,k)
        return self.search.ask(state,used,k)

    def work(self):
        a,b = self.search.work,self.other.policy.work
        c = self.proposer
        return [a[4]+b[4]+(c.decisions if c else 0),a[0]+b[0],
                a[1]+b[1]+(c.candidates_evaluated if c else 0),self.other.counts[1]]

    def act(self,used,k,ask):
        m = self.m
        state = m.start
        while k and not m.answer(state):
            q = self.query(state,used,k)
            check(0<q<m.full and q not in used,'Illegal action')
            col = m.column(q)
            state = update(state,col if ask(q) else ~col)
            used = used|{q}
            k -= 1
            check(live(state),'No live world')
        return m.answer(state),m.rows(state)


def inspect_one(reader,wave,m,arm,used,k):
    # A paid answer is never an input. The path to a failed test can
    # end in an overloaded state or an unresolved target at deadline.
    driver = Strategy(reader,wave,m,arm,k)
    def fail(state,used,h):
        if not live(state)&m.small or m.answer(state):
            return None
        if not h or m.price(state,h)>1<<h:
            return []
        q = driver.query(state,used,h)
        check(0<q<m.full and q not in used,'Illegal forecast')
        col = m.column(q)
        children = [update(state,x) for x in (~col,col)]
        check(sum(volume(m,x,h-1) for x in children)==volume(m,state,h),'Lost target path')
        for z,child in enumerate(children):
            if live(child)&m.small:
                tail = fail(child,used|{q},h-1)
                if tail is not None:
                    return [[q,z]]+tail
        return None
    result = fail(m.start,used,k)
    work = driver.work()
    check(work[0]<=k*volume(m,m.start,k),'Exceeded target volume limit')
    return result,work


def dispatch(reader,wave,m,used,k,program):
    a,b,c,d,e = program
    if not m.small or m.price(m.start,k)>1<<k or m.answer(m.start):
        # All guarantees coincide in these states, by monotonicity,
        # capacity or uniqueness. Preserve existing actions.
        return 0,[]
    bills = []
    for arm,win in ((a,b),(c,d)):
        failure,cost = inspect_one(reader,wave,m,arm,used,k)
        bills.append([arm,failure,cost])
        if failure is None:
            return win,bills
    return e,bills
