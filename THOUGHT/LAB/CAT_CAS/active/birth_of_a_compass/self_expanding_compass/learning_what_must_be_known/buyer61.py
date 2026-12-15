"""Wake a separate inverse problem for each disturbed phase of an early clock.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from collections import defaultdict
from types import FunctionType
from source61 import require
from search61 import Book,offer,summary,common,indices
from schedule60 import END,FUTURE,SIZE,ladder,opportunities,threshold
from buyer60 import challenge,prior,GUARD


def trains(n,m,work):
    # Quotient time is (t-r)/d. All longer period changes confined
    # to this r become columns of ordinary periods 2 through m.
    out = []
    W = (n+63)//64
    for h in range(2,m+1):
        copies = (n+h-1)//h
        stripe = ((1<<(copies*h))-1)//((1<<h)-1)
        out.extend((stripe<<j)&((1<<n)-1) for j in range(h))
        work["trains"] += 5+3*W*W+h*(2*W+2)
    return out


def join(atoms,mask,y,target,depth,work,all_costs=False):
    # Independent algebraic foil. Bucket every observed signature.
    # Include zero atoms explicitly so even silent programs compete.
    W = (max(mask,target).bit_length()+63)//64
    if not all_costs and not y:
        return 0,(0,)
    buckets = defaultdict(set)
    for x in (0,*atoms):
        buckets[x&mask].add(x&target)
        work["bucket"] += 5*W+2
    if not all_costs and y in buckets:
        return 1,tuple(sorted(buckets[y]))
    if depth<2:
        return None
    out = set()
    for key,values in buckets.items():
        candidates = buckets.get(y^key)
        work["bucket"] += 3*W+2
        if candidates:
            out.update(a^b for a in values for b in candidates)
            work["bucket"] += (2*W+2)*len(values)*len(candidates)
    work["bucket"] += len(out)*(1+len(out).bit_length())*W
    return (2,tuple(sorted(out))) if out else None


class Lane:
    def __init__(self,r,d,atoms,book,history,code,rule,mode,work):
        self.r,self.d,self.code,self.rule,self.mode,self.work = r,d,code,rule,mode,work
        self.atoms,self.book = atoms,book
        self.seen = self.y = self.questions = self.count = 0
        self.limit = 1 if mode=="single" else 2
        self.window = (1<<((END+d-1-r)//d))-1
        self.request = sum(1<<(t//d) for t in range(FUTURE,FUTURE+SIZE) if t%d==r)
        self.all = self.window|self.request
        self.ans = None
        self.words = (self.all.bit_length()+63)//64
        for t,z in history:
            if t%d==r:
                self.seen |= 1<<(t//d)
                if z<0:
                    self.y |= 1<<(t//d)
        work["awake"] += 3*len(history)+3*SIZE+4*self.words*(1+self.seen.bit_count())
        self.rebuild()
        self.refresh()

    def rebuild(self):
        self.count += 1
        if self.mode=="analytic":
            self.ans = join(self.atoms,self.seen,self.y,self.all,self.limit,self.work)
        else:
            self.ans = self.book.solve(self.seen,self.all,self.y,self.limit,self.code,self.work)

    def refresh(self):
        self.questions = offer(self.ans,self.request,self.window,self.rule,self.work)

    def update(self,t,z):
        q = 1<<(t//self.d)
        self.seen |= q
        if z<0:
            self.y |= q
        self.work["filter"] += 4*self.words
        if not self.ans:
            # Impossible stays impossible on any extension.
            return
        depth,values = self.ans
        left = tuple(v for v in values if bool(q&v)==(z<0))
        self.work["filter"] += (self.words+2)*len(values)
        if left==values:
            return
        if not left:
            self.rebuild()
        else:
            self.ans = depth,left
        self.refresh()

    def decide(self):
        answer = summary(self.ans,self.request)
        self.work["choice"] += (self.words+3)*(1+(len(self.ans[1]) if self.ans else 0))
        if self.mode=="strict":
            # Also protect against longer explanations in an already
            # detected component. Undetected components remain provisional.
            answer = join(self.atoms,self.seen,self.y,self.request,2,self.work,True)
        final = common(answer)
        log = [self.r,self.seen.bit_count(),self.y.bit_count(),self.count,
               self.ans[0] if self.ans else -1,len(self.ans[1]) if self.ans else 0,
               len(answer[1]) if answer else 0,
               [self.r+self.d*j for j in indices(final)] if final is not None else None]
        return log


def extend(pred,evidence,observe,cap,policy,mode,work,ordinal,tests,confirmations):
    code,timing,rule = policy
    p,tape = pred
    d = len(tape)
    def value(t):
        q,j = divmod(t-(FUTURE-1),d)
        return tape[j]*p**(q%2)
    start = evidence[-1][0]+1
    opening = len(evidence)
    work["validate"] += 6*opening
    require(all(not x or x==value(t) for t,x in evidence),"provisional")
    history = [(t,1) for t,x in evidence if x]
    lengths = ladder(d)
    rows,live = opportunities(start,lengths,[t for t,z in history],work)
    work["init2"] += len(lengths)+len(history)+live
    exposed = bytearray(live)
    lanes = {}
    impossible = False
    surprise = None
    atoms = book = None
    awake = blank = deviation = naive = 0
    ceiling = cap-1-GUARD
    for t in range(start,FUTURE-1):
        audit = t>=END
        r = t%d
        lane = lanes.get(r)
        work["phase"] += 2
        if impossible and not audit:
            continue
        if not audit:
            if len(evidence)>=ceiling:
                continue
            if lane:
                work["active"] += 2*lane.words+3
                if not lane.questions&(1<<(t//d)):
                    continue
                awake += 1
            else:
                j = t-start
                sites = rows[j]
                work["evaluate"] += 2+len(sites)*2
                if not sites:
                    continue
                gain = sum(1-exposed[u] for u in sites)
                work["evaluate"] += 8
                if not gain or gain*16<threshold(timing,j,len(rows),len(lengths)):
                    continue
                naive += 1
        base = value(t)
        x = observe(t,16+int(base<0 if audit else base>0))
        evidence.append((t,x))
        work["buy"] += 10
        if not x:
            blank += int(bool(lane))
            continue
        z = x*base
        history.append((t,z))
        if z<0:
            deviation += 1
            if surprise is None:
                surprise = t
        if impossible:
            continue
        if lane:
            lane.update(t,z)
        elif z<0:
            if atoms is None:
                n = (FUTURE+SIZE+d-1)//d
                atoms = trains(n,639//d,work)
                if mode!="analytic":
                    book = Book(atoms,n,work)
            lanes[r] = Lane(r,d,atoms,book,history,code,rule,mode,work)
        elif not audit:
            work["paint"] += len(sites)+1
            for u in sites:
                exposed[u] = 1
        if r in lanes and lanes[r].ans is None:
            impossible = True
    require(len(evidence)<cap and [t for t,x in evidence[-GUARD:]]==list(range(END,FUTURE-1)),
            "incomplete guard")
    log = [lane.decide() for lane in lanes.values()]
    if not log:
        answer = pred
    elif any(x[-1] is None for x in log):
        answer = None
    else:
        flip = {t for row in log for t in row[-1]}
        work["emission"] += 8*SIZE+len(flip)
        answer = [1,[1,*[value(t)*(-1 if t in flip else 1) for t in range(FUTURE,FUTURE+SIZE)]]]
    work["total"] += live
    spec = dict(base=[d,p],start=start,opening=opening,naive=naive,awake=awake,blank=blank,
                surprise=surprise,deviation=deviation,impossible=impossible,lanes=log)
    return answer,dict(used=len(evidence),early=len(evidence)-GUARD,opening=ordinal,
        nonblank=len(history),live=len(log) or 1,remaining=live-sum(exposed),work=dict(work),
        challenges=tests,confirmed=confirmations,experiment=spec),evidence


def controller(delay,plan,rule,packed,mode,cap):
    engine = FunctionType(challenge.__code__,dict(challenge.__globals__,extend=extend))
    def start(skip):
        def phase(program,terms,observe,level):
            return engine(program,terms,observe,level,skip,cap,packed,mode)
        return phase
    factory = FunctionType(prior.__code__,dict(prior.__globals__,start_at=start))
    return factory(delay,plan,rule,"one")
