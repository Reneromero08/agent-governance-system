"""Build future experiments using only the two recovered laws and the discrepancy machine.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor tables and automaton, public target predicate and allowance
VERIFICATION INPUTS: separate literal simulations, post-freeze panels and recorded failures
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from functools import lru_cache
from random import Random
from evidence import check,ident
from sensor_program import predicted,act,traced,cost
from error_language import step


def unique(bits):
    if bits and ((bits&-bits).bit_length()-1)//2==(bits.bit_length()-1)//2:
        return (bits.bit_length()+1)//2
    return None


def ids(bits):
    while bits:
        bit = bits&-bits
        yield bit.bit_length()-1
        bits ^= bit


class Model:
    def __init__(self,reader,n,cap):
        self.n,self.cap = n,cap
        self.full = (1<<n)-1
        self.laws = tuple(reader[20][:2])
        self.machine = tuple(reader[22])
        check(len(self.laws)==2 and len(self.machine)==4,'Two sensors, two live states')
        self.all = (1<<(2*self.full))-1
        self.targets = sum(3<<(2*(s-1)) for s in range(1,1<<n) if s.bit_count()<=2)
        self.blockers = self.all^self.targets
        self.cols = [0]+[sum(predicted(d,s,q)<<(2*s-2+j) for j,d in enumerate(self.laws)
                           for s in range(1,self.full+1)) for q in range(1,self.full)]
        self.allq = (1<<self.full)-2
        self.root = (self.all,0)
        self.legal = [[0,1,1]]
        self.imbalance = [(0,0)]
        for _ in range(cap):
            v = self.legal[-1]
            a,b = [(v[step(self.machine,j,0)],v[step(self.machine,j,1)]) for j in (1,2)]
            self.imbalance.append((a[0]-a[1],b[0]-b[1]))
            self.legal.append([0,sum(a),sum(b)])
        self.splits = tuple((j,step(self.machine,j+1,k),k) for j in (0,1) for k in (0,1)
                            if step(self.machine,j+1,k))

    def move(self,state,q,reply):
        right = self.cols[q] if reply else self.all^self.cols[q]
        selector = right,self.all^right
        out = [0,0,0]
        for j,s,k in self.splits:
            out[s] |= state[j]&selector[k]
        return out[1],out[2]

    def choose(self,code,state,left,remaining):
        p,r = state
        u,v = p&self.targets,r&self.targets
        w,z = p^u,r^v
        a,b,c,i,j,t = code
        f,g = self.imbalance[remaining]
        scales = (0,1,2,3,4,6,9,remaining,f,g,f+2,2*f,remaining*remaining)
        x,y = scales[i],scales[j]
        base = x*u.bit_count()+y*v.bit_count()
        other = x*w.bit_count()+y*z.bit_count()
        best = chosen = None
        for q in ids(left):
            h = self.cols[q]
            small = 2*(x*(u&h).bit_count()+y*(v&h).bit_count())-base
            large = 2*(x*(w&h).bit_count()+y*(z&h).bit_count())-other
            loss = (a*small+b*large)*small+c*large*large
            secondary = (0,abs(small),abs(large),abs(small+large),
                         abs(self.n-2*q.bit_count()),q.bit_count())[t]
            key = loss,secondary
            if best is None or key<best:
                best,chosen = key,q
        return chosen

    def sweep(self,code,seed=0,record=False):
        # One path for every complete legal schedule, including faults
        # after the reader stops. This fixes the denominator across arms.
        frontier = [(self.root,self.allq,())]
        totals = paid = failures = lost = nodes = scans = worst = 0
        witness = None
        leaves = []
        fixed = Random(seed).sample(range(1,self.full),self.cap)
        while frontier:
            state,left,log = frontier.pop()
            seen = state[0]|state[1]
            if not seen:
                continue
            depth = len(log)
            rem = self.cap-depth
            answer = unique(seen)
            if not rem or answer or not seen&self.targets:
                if record:
                    leaves.append((log,state,answer))
                v = self.legal[rem]
                count = sum(bits.bit_count()*v[i+1] for i,bits in enumerate(state))
                totals += count
                paid += count*depth
                worst = max(worst,depth)
                if answer is None and seen&self.targets:
                    lost |= seen&self.targets
                    failures += sum((bits&self.targets).bit_count()*v[k+1]
                                    for k,bits in enumerate(state))
                    if witness is None:
                        witness = log,state
                continue
            nodes += 1
            if code=='fixed':
                q = fixed[depth]
                scans += 1
            else:
                q = self.choose(code,state,left,rem)
                scans += left.bit_count()
            check(left>>q&1,'Reused probe')
            for bit in (1,0):
                frontier.append((self.move(state,q,bit),left^(1<<q),log+((q,bit),)))
        check(totals==2*self.full*self.legal[self.cap][1],'Incomplete future')
        target = self.targets.bit_count()
        return dict(rank=(lost.bit_count(),failures,paid),robust=target-lost.bit_count(),
                    target=target,total=totals,small=target*self.legal[self.cap][1],
                    worst=worst,nodes=nodes,scans=scans,lost=lost,
                    witness=witness,leaves=leaves)


VOLUME = (1,2,1,8,9,0)
BALANCE = (1,2,1,1,1,0)
CONFLICT = (1,2,0,8,9,0)


def inherited(reader,model):
    # Compare the same virtual task under the original and new
    # semantics. Only the original policy determines these questions.
    stats = [0]*4
    first = None
    n = model.n
    for i in ids(model.targets):
        s = 1+i//2
        for f in range(-1,cost(n)):
            def emit(q):
                return (model.cols[q]>>i&1)^int(len(log)==f)
            ask,log = traced(n,emit,cost(n))
            act(n,reader[20],ask)
            clean = model.all
            state = model.root
            for q,z in log.items():
                clean &= model.cols[q] if z else model.all^model.cols[q]
                state = model.move(state,q,z)
            a,b = unique(clean),unique(state[0]|state[1])
            check((state[0]|state[1])>>i&1 and b in (None,s),'Simulation error')
            if first is None and a is not None and a!=s and b is None:
                first = list(log.items()),i,clean,state
            for j,v in enumerate((1,a==s,a is not None and a!=s,b==s)):
                stats[j] += v
    return dict(counts=stats,witness=first)
