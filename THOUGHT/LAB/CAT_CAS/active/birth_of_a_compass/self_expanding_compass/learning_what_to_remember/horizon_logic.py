"""Generate possible histories and compare interventions while carrying all worlds.

FRAME: bridge
CONSTRUCTION INPUTS: inherited query and sensor programs, remaining budget and allowed error count
VERIFICATION INPUTS: literal world sets, new switch banks, independent path totals and cold readout
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from math import comb
from evidence import check
from future_questions import Model,unique
from continue_reading import move,start,live

CONFLICT = (1,2,0,1,0)
FEATURES = ('budget','worlds','targets','blockers','clean','one','spent',
            'unspent','target share in eighths','target volume bits minus budget plus 8')


def inherited(reader):
    a,b,c,x,y,t = reader[23]
    check((x,y,t)==(5,9,5) and reader[22]==[1,2,2,0],'Different prior')
    return a,b,c,0,1


def weights(i,k):
    return ((6,6,1),(comb(k-1,2),k-1,1),(1,1,1),(0,0,1),
            (k*k,k,1),(1+k+comb(k,2),k+1,1),(6,2,1),(1,2,4))[i]


def fixed(score):
    return (0,0,0)+tuple(score)*2


def size(state,k,subset):
    counts = 1+k+comb(k,2),1+k,1
    return sum((x&subset).bit_count()*v for x,v in zip(state,counts,strict=True))


def observe(m,state,k):
    count = live(state).bit_count()
    good = (live(state)&m.targets).bit_count()
    a,b,c = [p.bit_count() for p in state]
    return (k,count,good,count-good,a,b,c,a+b,8*good//count,
            8+(max(1,size(state,k,m.targets))-1).bit_length()-k)


def select(rule,m,state,k):
    feature,threshold,_ = rule[:3]
    j = 3 if observe(m,state,k)[feature]<=threshold else 8
    return tuple(rule[j:j+5])


def tally(r,s):
    return tuple(a+b for a,b in zip(r,s,strict=True))


def prefix_pool(m,program):
    # No oracle. Let the earlier rule choose the question, then consider
    # both replies, even a reply that falsifies its narrow error model.
    def visit(state,left,log):
        w = state[0]|state[1]
        if unique(w) or not w&m.targets or len(log)==m.cap:
            family = start(m,log)
            if live(family)&m.targets and not unique(live(family)):
                yield log,family,left
            return
        q = m.choose(program,state,left,m.cap-len(log))
        for z in range(2):
            yield from visit(m.move(state,q,z),left^(1<<q),log+((q,z),))
    return list(visit(m.root,m.allq,()))


def development(reader,n):
    m = Model(reader,n,n+5)
    pool = prefix_pool(m,reader[23])
    return m,pool


class Forecast:
    def __init__(self,m):
        self.m = m
        self.work = [0,0,0]
        self.order = [list(range(1,m.full)),sorted(range(1,m.full),key=int.bit_count),
                      sorted(range(1,m.full),key=lambda q:-q.bit_count())]

    def query(self,state,left,k,score):
        self.work[0] += 1
        a,b,c,i,t = score
        order = self.order[t]
        world = live(state)
        if not world&self.m.targets:
            self.work[1] += 1
            return next(q for q in order if (left>>q)&1)
        parts = [(s&self.m.targets,s&self.m.blockers,v)
                 for s,v in zip(state,weights(i,k),strict=True) if s and v]
        base = -sum(x.bit_count()*v for x,_,v in parts)
        other = -sum(y.bit_count()*v for _,y,v in parts)
        best = choice = None
        tried = set()
        self.work[1] += left.bit_count()
        for q in order:
            if not (left>>q)&1:
                continue
            h = self.m.cols[q]&world
            if h in tried:
                continue
            tried.add(h)
            u,w = base,other
            for x,y,v in parts:
                u += 2*v*(x&h).bit_count()
                w += 2*v*(y&h).bit_count()
            loss = (a*u+b*w)*u+c*w*w
            if best is None or loss<best:
                best,choice = loss,q
        self.work[2] += len(tried)
        return choice

    def plan(self,rule,state,left,k,chosen=None):
        # First four entries are the ordered utility, last is the tree.
        family = live(state)
        goal = family&self.m.targets
        out = unique(family)
        if not k or not family or out:
            if not out:
                return int(not goal),0,0,0,0
            return 1,size(state,k,goal),size(state,k,family),0,out
        score = select(rule,self.m,state,k) if rule[2] or chosen is None else chosen
        q = self.query(state,left,k,score)
        l,r = [self.plan(rule,move(self.m,state,q,z),left^(1<<q),k-1,score) for z in range(2)]
        return (l[0]*r[0],l[1]+r[1],l[2]+r[2],l[3]+r[3]-size(state,k,family),
                [q,l[-1],r[-1]])
