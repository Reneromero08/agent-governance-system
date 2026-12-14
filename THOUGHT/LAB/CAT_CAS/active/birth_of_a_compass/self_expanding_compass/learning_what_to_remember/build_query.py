"""Construct a legal observation by extending partial masks over the current family.

FRAME: bridge
CONSTRUCTION INPUTS: recovered machines, inherited capacity program, partial gate, public budget and used queries
VERIFICATION INPUTS: independent literal family, exhaustive small-mask controls and new metered devices
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions
"""
from evidence import check
from capacity_grammar import prices
from infer_pruning import join
from law_language import decode,emit
from sensor_program import predicted
from future_questions import ids


def response(reader,s,d,q):
    if d<2:
        return predicted(reader[20][d],s,q)
    return emit(decode(reader[26])[d-2],s,q)


def live(state):
    return state[0]|state[1]|state[2]


def update(state,same):
    a,b,c = state
    return a&same,(b&same)|(a&~same),(c&same)|(b&~same)


def fold(x,low):
    y = x|(x>>1)
    return (y|(y>>2))&low


class Bank:
    def __init__(self,reader,n,rows):
        # Compile the actual stored tables. A change of law must trigger
        # a new compiler check instead of silently using this specialization.
        check(reader[20][:2]==[4,6] and reader[25][:5]==[0,2,0,0,1] and
              decode(reader[26])==[((0,1,1,0),2),((0,1,1,2,2,2),2)],'Unknown language')
        self.rec = reader[25][5]
        self.n,self.full = n,(1<<n)-1
        names = sorted({s for s,d,t in rows})
        self.names = names
        self.low = ((1<<(4*len(names)))-1)//15
        self.laws = [self.low<<j for j in range(4)]
        index = {s:4*i for i,s in enumerate(names)}
        self.small = sum(15<<index[s] for s in names if s.bit_count()<=2)
        parts = [0,0,0]
        for s,d,t in rows:
            check(0<s<=self.full and 0<=t<=2 and 0<=d<4,'Malformed live world')
            parts[2-t] |= 1<<(index[s]+d)
        self.start = tuple(parts)
        check(live(parts).bit_count()==len(rows),'Duplicate live world')
        self.incidence = []
        for j in range(n):
            self.incidence.append(sum(15<<index[s] for s in names if s>>j&1))

    def rows(self,state):
        return sorted((self.names[j//4],j%4,2-i) for i,x in enumerate(state) for j in ids(x))

    def answer(self,state):
        x = live(state)
        lo,hi = ((x&-x).bit_length()-1)//4,(x.bit_length()-1)//4
        return self.names[lo] if x and lo==hi else 0

    def price(self,state,h,all_labels=False):
        # One maximum per small result, then one for the refusal class.
        _,i,j,k = prices(self.rec,h)
        a,b,c = state
        x = fold(a,self.low)
        y = fold(b,self.low)&~x
        z = fold(c,self.low)&~(x|y)
        t = -1 if all_labels else self.small
        big = i if x&~t else j if y&~t else k if z&~t else 0
        return i*(x&t).bit_count()+j*(y&t).bit_count()+k*(z&t).bit_count()+big

    def votes(self,features,free):
        # For each sensor compute the forced YES and forced NO sets.
        # All other worlds could vote either way on a completion.
        any_in,any_out,odd,many = features
        contain,overlap,parity,one = self.laws
        yes = ((contain&~any_out&~free)|(overlap&any_in)|
               (parity&odd&~free)|(one&any_in&~many&~free))
        no = ((contain&any_out)|(overlap&~any_in&~free)|
              (parity&~odd&~free)|(one&(many|(~any_in&~free))))
        return no,yes

    def column(self,q):
        f = (0,0,0,0)
        for i,x in enumerate(self.incidence):
            f = extend(f,x,(q>>i)&1)
        return self.votes(f,0)[1]


def extend(f,x,z):
    a,b,p,c = f
    return (a|x,b,p^x,c|(a&x)) if z else (a,b|x,p,c)


def loads(m,state,k,gate,columns):
    mode,how,off,depth = gate
    x,y = columns
    unknown = live(state)&~(x|y)
    values = []
    for z,v in enumerate(columns):
        same = v
        if mode==1 or mode==3+z:
            same |= unknown
        child = update(state,same)
        if mode==0:
            child = tuple(t&~unknown for t in child)
        values.append(m.price(child,max(0,k-depth)))
    return join(how,*values)>(1<<max(0,k-off)),values


def order(m,state,style):
    a,b,c = state
    mask = live(state)
    def weight(j):
        x = m.incidence[j]
        small = (x&mask&m.small).bit_count()
        num = (x&mask).bit_count()
        importance = 6*(x&a).bit_count()+2*(x&b).bit_count()+(x&c).bit_count()
        return (0,-num,-small,num,-importance,importance)[style]
    return sorted(range(m.n),key=weight)


def empty_cost():
    # partial assignments, complete masks, rejected partials, rejected
    # completions, decisions, no survivor in beam, heuristic truncations.
    return [0]*7


class Search:
    def __init__(self,m,program,arm='learned'):
        self.m = m
        self.program = program
        self.arm = arm
        self.work = empty_cost()

    def ask(self,state,used,k,details=None,control=None):
        m,work = self.m,self.work
        check(k>0 and not m.answer(state) and live(state),'Empty or solved')
        work[4] += 1
        gate = self.program[:4]
        width,style,priority,spare,prefer = self.program[4:]
        eligible = bool(live(state)&m.small) and m.price(state,k)<=1<<k
        blocked = set(used)|{0,m.full}
        active = m.small if live(state)&m.small else -1
        a,b,c = state
        def rank(q,y,complete):
            no,yes = y
            enable = eligible and self.arm!='ablate' and (complete or self.arm!='finished')
            if enable:
                cut,p = loads(m,state,k,gate,y)
                bound = max(p)
            else:
                cut,bound = False,0
            work[int(complete)] += 1
            work[2+int(complete)] += int(cut)
            if details is not None:
                details.append((q,cut,complete))
            # Distinct fallback objectives are offered even if the primary
            # capacity objective is ruled out or only large supports remain.
            def imbalance(v):
                x = v&active
                other = v&~active
                small = 6*((x&a).bit_count()+(x&b).bit_count())+(x&c).bit_count()
                big = 6*((other&a).bit_count()+(other&b).bit_count())+(other&c).bit_count()
                return small,big
            x,u = imbalance(no)
            z,v = imbalance(yes)
            t,w = x-z,u-v
            hybrid = 2*t*t+13*t*w+2*w*w
            mode = priority if eligible and not cut else spare
            tie = (q.bit_count(),-q.bit_count(),abs(m.n-2*q.bit_count()))[prefer]
            if mode==0:
                fit = hybrid
            elif mode==1:
                fit = abs(t+w)
            elif mode==2:
                fit = max(x+u,z+v)
            elif mode==3:
                fit = -(x+u)*(z+v)
            else:
                fit = 2*t*t+13*t*w
            cert = 0
            if complete and k==1:
                cert = -sum(bool(m.answer(update(state,f))) for f in (no,yes))
            return (cut,bound if not cut else 0,cert,fit,abs(t+w),tie,q)

        if control is not None:
            check(self.arm=='control','Control cannot supply learned questions')
            def score(q):
                col = m.column(q)
                return rank(q,(live(state)&~col,col),True)
            best = min(score(q) for q in control)
            work[5] += int(best[0])
            return best[-1]

        check(self.arm in ('learned','ablate','finished'),'Unknown method')
        steps = order(m,state,style)
        future = [0]*(m.n+1)
        for i in reversed(range(m.n)):
            future[i] = future[i+1]|m.incidence[steps[i]]
        beam = [(0,(0,0,0,0),tuple(blocked))]
        for i,j in enumerate(steps):
            options = []
            remaining = 1<<(m.n-i-1)
            for q,f,forbidden in beam:
                for z in (0,1):
                    taken = tuple(h for h in forbidden if h>>j&1==z)
                    if len(taken)==remaining:
                        continue
                    child = q|(z<<j)
                    new = extend(f,m.incidence[j],z)
                    known = m.votes(new,future[i+1])
                    key = rank(child,known,i==m.n-1)
                    options.append((key,child,new,taken))
            options.sort(key=lambda t:t[0])
            # Discard a whole cylinder if its lower bound excludes success.
            # If all retained assignments fail, switch to the fallback. This
            # is a beam failure and never a global impossibility claim.
            passed = [x for x in options if not x[0][0]]
            keep = passed or options
            work[6] += max(0,len(keep)-width)
            beam = [(q,f,t) for key,q,f,t in keep[:width]]
        work[5] += int(not passed)
        q = beam[0][0]
        check(q not in blocked,'Repeated query')
        return q
