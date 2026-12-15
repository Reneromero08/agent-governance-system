"""Post-grade, noiseless, simultaneous calendar for every possible pair of widths.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from collections import Counter,defaultdict
from heapq import heapify,heappop,heappush
from itertools import combinations_with_replacement
import sys
from source60 import require,fetch,seal,inspect,pin,HERE
from run60 import restore
from writer60 import load
from audit60 import END,TARGET,STRESS


def cover(s,known,widths,dates):
    # Necessary even if the true width were revealed after sampling.
    gain = defaultdict(int)
    cells = defaultdict(list)
    for h in widths:
        seen = {t%h for t in known}|{t%h for t in dates}
        for j in {t%h for t in TARGET}-seen:
            times = range(s+1+(j-s-1)%h,END,h)
            if not times:
                return (h,j)
            for u in times:
                gain[u] += 1
                cells[u].append((h,j))
    heap = [(-v,-k) for k,v in gain.items()]
    heapify(heap)
    hit = set()
    while heap:
        value,t = heappop(heap)
        if -value!=gain[-t]:
            if gain[-t]:
                heappush(heap,(-gain[-t],t))
            continue
        dates.add(-t)
        for h,j in cells[-t]:
            if (h,j) in hit:
                continue
            hit.add((h,j))
            for u in range(s+1+(j-s-1)%h,END,h):
                gain[u] -= 1
    return None


def forest(a,b,s,known,dates):
    # Nodes for both phase tables. The final two are normal and contrary.
    low = a+b
    hi = low+1
    par = list(range(hi+1))
    def find(x):
        while par[x]!=x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    def merge(x,y):
        u,v = find(x),find(y)
        par[u] = v
        return u!=v
    for t in known:
        z = hi if t==s else low
        merge(t%a,z)
        merge(a+t%b,z)
    for t in dates:
        merge(t%a,a+t%b)
    if find(low)==find(hi):
        return "clash",None
    need = {(find(t%a),find(a+t%b)) for t in TARGET if find(t%a)!=find(a+t%b)}
    if not need:
        return "agree",None
    u,v = min(need)
    # Give a concrete counterexample to the current schedule. Activate
    # one free component if the two values would otherwise be equal.
    hot = {find(hi)}
    if u not in hot and v not in hot:
        hot.add(v if u==find(low) else u)
    left = {j for j in range(a) if find(j) in hot}
    right = {j for j in range(b) if find(a+j) in hot}
    require(all((t%a in left)==(t==s)==(t%b in right) for t in known),"past")
    require(all((t%a in left)==(t%b in right) for t in dates),"answers")
    require(any((t%a in left)!=(t%b in right) for t in TARGET),"future")
    return "ambiguous",(par,find,merge,need)


def complete(a,b,s,detail):
    # Build a spanning forest of the contracted graph. Add only
    # edges on paths between still-unlinked target nodes. Called
    # only on pairs where no clash exists even with all dates.
    par,find,merge,need = detail
    roots = [find(i) for i in range(len(par))]
    tree = defaultdict(list)
    for t in range(END-1,s,-1):
        u,v = roots[t%a],roots[a+t%b]
        if merge(u,v):
            tree[u].append((v,t))
            tree[v].append((u,t))
    if any(find(u)!=find(v) for u,v in need):
        return None
    links = {}
    depth = {}
    for r in list(tree):
        if r in depth:
            continue
        depth[r] = 0
        queue = [r]
        for u in queue:
            for v,t in tree[u]:
                if v not in depth:
                    depth[v] = depth[u]+1
                    links[v] = (u,t)
                    queue.append(v)
    use = set()
    for u,v in need:
        while u!=v:
            if depth[u]<depth[v]:
                u,v = v,u
            u,t = links[u]
            use.add(t)
    return use


def plan(s,known,widths,paths):
    dates = {t for a,b,path in paths for t in path}
    counts = Counter(cases=1,initial=len(dates))
    failure = cover(s,known,widths,dates)
    if failure:
        h,_ = failure
        require(forest(h,h,s,known,range(s+1,END))[0]=="ambiguous","no self witness")
        counts["own_impossible"] += 1
        return None,counts,[h,h]
    counts["before_links"] += len(dates)
    pending = []
    for a,b,path in paths:
        state,detail = forest(a,b,s,known,dates)
        require((state=="clash")==bool(path),"clash vs path")
        counts[state] += 1
        if detail:
            pending.append((a,b))
    counts["unresolved"] += int(bool(pending))
    counts["many_clocks"] += int(counts["agree"]+counts["ambiguous"]>0)
    for a,b in pending:
        state,detail = forest(a,b,s,known,dates)
        if detail:
            extra = complete(a,b,s,detail)
            if extra is None:
                require(forest(a,b,s,known,range(s+1,END))[0]=="ambiguous","no joint witness")
                counts["cross_impossible"] += 1
                return None,counts,[a,b]
            counts["extra"] += len(extra)
            dates.update(extra)
    require(all(s<t<END for t in dates),"calendar")
    # Rebuild all equalities from scratch, including comparisons of a
    # law to itself. No information from actual replies is needed.
    for a,b in combinations_with_replacement(widths,2):
        require(forest(a,b,s,known,dates)[0]!="ambiguous","bad calendar")
    counts["certified"] += 1
    counts["total"] += len(dates)
    return sorted(dates),counts,None


def run(mode):
    *_,rules,level,feature,learner,params,reader = load()
    bags,tags = restore()
    data,sha = fetch("paths60")
    require(tags==data["shards"] and reader==data["reader"],"source")
    twins,key = fetch("twins60")
    require(key==data["twins"],"wrong cases")
    targets = {(r[0],r[1]) for r in twins["cases"]}
    scopes = {k:Counter() for k in ("all","stress","twins")}
    rows = []
    for i,name,s,widths,budget,paths,_,_ in data["rows"]:
        entry = bags[i][name]
        known = [t for t,x in inspect(entry,feature,learner,rules,params) if t<=s]
        require(known[-1]==s,"wrong prefix")
        dates,c,fail = plan(s,known,widths,paths)
        if dates is not None:
            used = entry["notes"]["active"]["reference"]["follow"]
            c.update(fits=int(len(dates)<=budget),under_used=int(len(dates)<=used),
                     budget=budget,used=used,fit_many=int(len(dates)<=budget and c["many_clocks"]))
        for key in ["all"]+(["stress"] if name in STRESS else [])+(["twins"] if (i,name) in targets else []):
            scopes[key].update(c)
        rows.append([i,name,s,budget,dates,fail,c])
    print("guarantees",{k:dict(c) for k,c in scopes.items()},flush=True)
    seal("construct60",dict(reader=reader,paths=sha,code=pin(HERE/"construct60.py"),
         totals=scopes,rows=rows),mode)


if __name__=="__main__":
    run(sys.argv[1])
