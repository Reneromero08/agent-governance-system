"""Certified feedback decisions vs. exact fixed threshold covers.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the trace geometry from one spatial wave and actively split genuine oldforms
OFF-FRAME: normalized equal trace, bounded dimension and level, divisor law family, rational commuting involutions
"""
from shared import *
def bounds(m,h,c):
    x=(-2*pi*c["r"]/h).exp()
    r=c["r"]
    b=arb(h*h)/m["N"]*tail((-2*pi*h/m["N"]).exp(),1)
    y=r*sum(arb(Q(t))*x**i for i,t in enumerate(c["signed"],1))
    u=(y+err(b+r*tail(x,23)))*budget+err(arb(1))
    return [int(u.lower().floor().unique_fmpz()),int(u.upper().ceil().unique_fmpz())]
def distinct(tab):
    return sum(not (a[1]<b[0] or b[1]<a[0]) for a,b in combinations(tab,2))
def walk(tabs,live,depth):
    if len(live)==1:
        return [live[0]]
    best=None
    for i,row in enumerate(tabs):
        order=sorted(live,key=lambda j:row[j][0])
        for k in range(1,len(order)):
            low,high=order[:k],order[k:]
            wide=max(k,len(high))
            if wide>2**(depth-1):
                continue
            a=max(row[j][1] for j in low)
            b=min(row[j][0] for j in high)
            if a<b:
                item=(wide,a-b,i,(a+b)//2,low,high)
                if best is None or item<best:
                    best=item
    need(best is not None,"no balanced question")
    _,_,i,t,L,R=best
    return [i,t,walk(tabs,L,depth-1),walk(tabs,R,depth-1)]
def bits(k):
    while k:
        x=k&(-k)
        yield x
        k-=x
def cover(tabs):
    # Candidate thresholds at every left endpoint of a separation interval.
    menu=[(i,t) for i,row in enumerate(tabs) for t in sorted(set(v[1] for v in row))]
    rows=[]
    for a,b in combinations(range(len(tabs[0])),2):
        usable=0
        for j,(i,t) in enumerate(menu):
            x,y=tabs[i][a],tabs[i][b]
            if x[1]<=t<y[0] or y[1]<=t<x[0]:
                usable|=1<<j
        need(usable,"indistinguishable")
        rows.append(usable)
    minimal=[]
    for r in sorted(set(rows),key=lambda r:(r.bit_count(),r)):
        if not any(m&r==m for m in minimal):
            minimal.append(r)
    target=(1<<len(minimal))-1
    columns={1<<j:sum(1<<i for i,r in enumerate(minimal) if (r>>j)&1) for j in range(len(menu))}
    keep=[]
    for b,s in sorted(columns.items(),key=lambda t:-t[1].bit_count()):
        if not any(s&columns[c]==s for c in keep):
            keep.append(b)
    mask=sum(keep)
    minimal=[t&mask for t in minimal]
    def greedy(t):
        chosen=0
        while t:
            c=max(keep,key=lambda b:(columns[b]&t).bit_count())
            t&=~columns[c]
            chosen|=c
        return chosen
    @lru_cache(None)
    def solve(t):
        if not t:
            return 0
        options=[minimal[b.bit_length()-1] for b in bits(t)]
        opts=min(options,key=int.bit_count)
        best=greedy(t)
        disjoint=0
        lb=0
        for r in sorted(options,key=int.bit_count):
            if not disjoint&r:
                lb+=1
                disjoint|=r
        for c in sorted(bits(opts),key=lambda b:-(columns[b]&t).bit_count()):
            if best.bit_count()==lb:
                break
            s=solve(t&~columns[c])|c
            if s.bit_count()<best.bit_count():
                best=s
        return best
    sol=solve(target)
    need(all(sol&r for r in rows),"cover")
    return [list(menu[b.bit_length()-1]) for b in bits(sol)],len(minimal),solve.cache_info().misses
def decide(m):
    n=len(m["options"])
    tabs=[[bounds(m,h,c) for c in m["options"]] for h in heights]
    D=(n-1).bit_length()
    tree=walk(tabs,list(range(n)),D)
    fixed,k,nodes=cover(tabs)
    print(m["N"],n,D,len(fixed),k,nodes,list(map(distinct,tabs)),flush=True)
    return dict(tabs=tabs,tree=tree,depth=D,fixed=fixed,collisions=list(map(distinct,tabs)),search=nodes)
if __name__=="__main__":
    guard(["model"],"policy")
    save("policy",[decide(m) for m in load("model")])
