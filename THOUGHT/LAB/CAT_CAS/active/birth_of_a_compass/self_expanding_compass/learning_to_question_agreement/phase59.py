"""Post-grade test of phase transport and of active sensing with one scalar per question.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
import sys
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
from math import gcd,lcm
from random import Random
from source59 import HERE,pin,seal,fetch,require
from network59 import compile_policy,static
from grammar59 import expand
from run59 import READER

UNIT = (1+0j,1j,-1+0j,-1j)


def sensor():
    # The same four measurements of the real part for everyone. The
    # fifth measurement can target a quadrature at any of four dates.
    groups = defaultdict(list)
    def value(a,d,t):
        return UNIT[(a+d*t)%4]
    for a,d in product(range(4),repeat=2):
        groups[tuple(int(value(a,d,t).real) for t in range(4))].append((a,d))
    def score(group,t,angle):
        return len({(value(a,d,t)*angle).real for a,d in group})
    chosen = []
    for trace,group in sorted(groups.items()):
        gain,t,axis = max((score(group,t,axis),-t,j)
                          for t in range(4,8) for j,axis in enumerate((1,-1j)))
        chosen.append([list(trace),group,-t,axis,gain])
    fixed = [sum(score(group,t,-1j) for group in groups.values()) for t in range(4,8)]
    result = dict(real=len(groups),norm=1,fixed=fixed,active=sum(x[-1] for x in chosen),choices=chosen)
    # Initial conjecture that one chosen observation resolves every
    # group was false. On the all-zero trace there are FOUR clocks.
    # Count distinct transcripts and cost separately.
    unique = defaultdict(set)
    paid = 0
    for trace,group,t,axis,_ in chosen:
        for a,d in group:
            replies = ()
            if len(group)>1:
                replies = (int((value(a,d,t)*(1,-1j)[axis]).real),)
            if len(group)>2:
                replies += (int(value(a,d,t+1).imag),)
            unique[tuple(trace)].add(replies)
            paid += len(replies)
    result.update(two=sum(map(len,unique.values())),paid=paid)
    require((result["real"],max(fixed),result["active"],result["two"],paid)
            ==(9,12,14,16,16),"projection")
    return result


def incompatible(h,k,p,q):
    # Weighted disjoint sets on the TIME variables, with no anchored
    # values. Each offset is a phase relative to the parent, mod four.
    parent = []
    offset = []
    def find(i):
        if parent[i]!=i:
            root,x = find(parent[i])
            offset[i] = (offset[i]+x)%4
            parent[i] = root
        return parent[i],offset[i]
    for t in range(2*(h+k)):
        parent.append(t)
        offset.append(0)
        for width,phase in ((h,p),(k,q)):
            if t<width:
                continue
            u,a = find(t)
            v,b = find(t-width)
            if u==v:
                if (a-b-phase)%4:
                    return t
            else:
                parent[u] = v
                offset[u] = (phase+b-a)%4


def literal(h,k,p,q):
    # Directly enumerate both seed words using complex multiplication.
    # The best common prefix is the latest first mismatch.
    span = 2*(h+k)
    best = 0
    for x in product(UNIT,repeat=h+k):
        a,b = list(x[:h]),list(x[h:])
        for t in range(span):
            if t>=h:
                a.append(a[t-h]*UNIT[p])
            if t>=k:
                b.append(b[t-k]*UNIT[q])
            if a[t]!=b[t]:
                best = max(best,t)
                break
        else:
            return None
    return best


def horizon():
    totals = Counter()
    for h,k,p,q in product(range(1,25),range(1,25),range(4),range(4)):
        g = gcd(h,k)
        r = (p*(k//g)-q*(h//g))%4
        expected = h+k-g if r else None
        require(incompatible(h,k,p,q)==expected,"cycle")
        roots = [u for u in range(4) if u*(h//g)%4==p and u*(k//g)%4==q]
        require(len(roots)==int(not r),"compatible frame")
        if h+k<=6:
            require(literal(h,k,p,q)==expected,"enumeration")
            totals["enumerated"] += 1
        totals.update(pairs=1,conflict=int(bool(r)),earlier=int(bool(r) and expected<lcm(h,k)),
                      quarter=int(r%2==1),flat=int(r==0))
    require(incompatible(2,3,1,0)==4 and incompatible(2,3,3,0)==4,"witness")
    return totals


def game(h,k,p,q,dates,pins):
    # Full four-way minimax. Ground truth stays in the original frame.
    @lru_cache(None)
    def solve(step,col):
        if step==len(dates):
            return len(dates)+1
        t = dates[step]
        skip = solve(step+1,col)
        worst = 0
        for raw in range(4):
            a,b = t%h,h+t%k
            u,v = (raw-p*(t//h))%4,(raw-q*(t//k))%4
            if col[a] in (-1,u) and col[b] in (-1,v):
                arr = list(col)
                arr[a],arr[b] = u,v
                worst = max(worst,solve(step+1,tuple(arr)))
        return min(skip,1+worst)
    cost = solve(0,pins)
    states = solve.cache_info().currsize
    solve.cache_clear()
    return (cost if cost<=len(dates) else None),states


def transport(terms):
    # Two distinct normalized anchor colors. A common phase reference
    # per slot lets the original binary recursion operate without edits.
    rng = Random(5900421)
    totals = Counter()
    samples = []
    for h,k in product(range(1,6),repeat=2):
        g = gcd(h,k)
        for u in range(4):
            p,q = u*(h//g)%4,u*(k//g)%4
            for r in range(12):
                i,j = rng.randrange(h),rng.randrange(k)
                a = rng.randrange(4)
                b = (a+1+r%3)%4
                pins = [-1]*(h+k)
                pins[i],pins[h+j] = (a+u*(i//g))%4,(b+u*(j//g))%4
                dates = sorted(rng.sample(range(2*lcm(h,k)+5),rng.randrange(2,8)))
                edges = [(t%h,h+t%k) for t in dates]
                d,work,_ = compile_policy(h+k,edges,(i,h+j),len(dates),terms,True)
                truth,states = game(h,k,p,q,dates,tuple(pins))
                require(truth==d,"phase transport")
                distance = static(h+k,edges,(i,h+j))
                naive = None if pins[i]==pins[h+j] else d
                totals.update(tested=1,states=states,words=work["word_units"],
                              nonreal=int(bool((p|q)&1)),wrong_frame=int(naive!=truth),
                              accepted=int(d is not None),gain=int(bool(d and d<distance)))
                if naive!=truth and len(samples)<4:
                    samples.append([h,k,p,q,dates,pins,d])
    require(totals["wrong_frame"]>0,"insensitive control")
    return totals,samples


def run(mode):
    from nineteenth59 import load
    program,*_,tag = load()
    require(tag==READER,"binding")
    groups = sensor()
    counts = horizon()
    trials,examples = transport(expand(program))
    print("classes",{k:v for k,v in groups.items() if k!="choices"},flush=True)
    print("cycles",dict(counts),"networks",dict(trials),examples[:1],flush=True)
    seal("phase59",dict(reader=tag,sensors=groups,cycles=counts,transport=trials,
                        witnesses=examples,code=[pin(HERE/f) for f in
                        ("phase59.py","grammar59.py","network59.py")]),mode)


if __name__=="__main__":
    run(sys.argv[1])
