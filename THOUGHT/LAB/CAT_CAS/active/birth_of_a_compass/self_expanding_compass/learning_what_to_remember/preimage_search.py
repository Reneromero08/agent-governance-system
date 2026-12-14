"""Choose a conditional query proposal without searching complete masks.

FRAME: bridge
CONSTRUCTION INPUTS: public family, inherited machines and selected traversal
VERIFICATION INPUTS: fresh masked instruments, literal fibers, ablations and verified answer paths
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
"""
from random import Random
from evidence import check
from build_query import live,update,Search
from pair_language import Fiber,machines


def context(m,k):
    return 2 if not m.small else int(m.price(m.start,k)>1<<k)


def proposals(bank,m,state,used,k,spec,counts):
    op,style,rank,focus = spec
    rng = Random(171398+m.n*17+sum(used)*193+k*551)
    rows = m.rows(state)
    rng.shuffle(rows)
    def priority(row):
        s,d,r = row
        size = s.bit_count()
        return (0,-r,r,-size,size,-r*size)[style]
    rows.sort(key=priority)
    candidates = set()
    for loop in range(6):
        a = rows[(0,loop,loop*2)[focus]%len(rows)]
        # Pick a different live support, even if a sensor is ambiguous.
        b = next(x for i in range(len(rows))
                 if (x:=rows[(loop+1+i)%len(rows)])[0]!=a[0])
        fiber = Fiber(bank,m.n,a,b,op,used|candidates)
        counts[0] += 1
        counts[1] += len(fiber.stack)*(4 if isinstance(bank[a[1]],int) else len(bank[a[1]][0])//2)*(
            4 if isinstance(bank[b[1]],int) else len(bank[b[1]][0])//2)
        counts[2] += len(fiber.used)
        if not fiber.size:
            counts[3] += 1
            continue
        at = (rng.randrange(fiber.size),0,fiber.size-1,(loop&1)*(fiber.size-1))[rank]
        candidates.add(fiber.select(at))
    # Pad an empty or short menu by drawing ranks in the legal universe
    # with forbidden points removed. No rejection loop or mask scan.
    while len(candidates)<6:
        denied = sorted(used|candidates)
        q = rng.randrange(1,m.full-len(denied))
        for bad in denied:
            if q>=bad:
                q += 1
            else:
                break
        check(0<q<m.full and q not in denied,'Bad unranking')
        candidates.add(q)
    return sorted(candidates)


class Driver:
    def __init__(self,reader,m,program,k,control='normal'):
        self.bank = machines(reader)
        self.m = m
        self.counts = [0]*4
        self.route = context(m,k)
        offset = 4*self.route
        spec = list(program[offset:offset+4])
        if spec[0] and control=='uniform':
            spec[0] = 15
        if control=='beam':
            spec[0] = 0
        self.spec = spec
        self.policy = Search(m,reader[27],'control' if spec[0] else 'learned')

    def query(self,state,used,k):
        qs = proposals(self.bank,self.m,state,used,k,self.spec,self.counts) if self.spec[0] else None
        return self.policy.ask(state,used,k,control=qs)

    def act(self,used,k,ask):
        state,m = self.m.start,self.m
        while k and not m.answer(state):
            q = self.query(state,used,k)
            z = ask(q)
            col = m.column(q)
            state = update(state,col if z else ~col)
            check(live(state),'Empty posterior')
            used = used|{q}
            k -= 1
        work = self.policy.work
        check(work[1]<=6*work[4],'Proposal budget')
        return m.answer(state),work,m.rows(state)
