"""Generate a wave-only route from the untyped recorder's collision components.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh forecast243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from collections import Counter, defaultdict
from itertools import combinations, product
from math import comb
from hashlib import sha256

from blind_atoms242 import complete
from bound235 import load, pins
from compass_hop import Walker
from forecast241 import H, B, C, T
from hop242 import wave_tape
from mera242 import ERR, ctx
from peel227 import need, save, mode, encoded, digest
from rivals242 import routes, price

FIRST = 86
STUDY = "trained243.json"
FROZEN = "forecast243.json"
PLAN = "PLAN243.md"


def graph(left,right,axis,anchored):
    """The same error graph as in 242, with the packet count inferred."""
    g = defaultdict(dict)
    def add(a,b,edge):
        g[a][b] = g[b][a] = edge
    for j,row in enumerate((left,right)):
        for cell in row:
            x, = axis.intersection(cell)
            pkt = tuple(sorted(set(cell)-axis))
            v = ("value",j,x)
            add(v,("report",x),(0,1,0))
            add(v,("packet",pkt),(0,0,1))
            if j==0:
                if anchored:
                    add(("wave",x),v,(1,0,0))
                else:
                    add(("wave",x),("report",x),(1,1,0))
    return g


def parts(left,right,axis,anchored):
    # Keep disconnected pieces separate. Refuse to summarize a nonuniform
    # component by a common radius without further analysis.
    g = graph(left,right,axis,anchored)
    distances = {}
    for i in axis:
        paths = routes(g,("wave",i))
        distances[i] = {k:price((paths["wave",k],),(ERR*C,H*C,B))
                        for k in axis if k!=i and paths["wave",k]}
    sizes = []
    unseen = set(axis)
    while unseen:
        i = min(unseen)
        piece = {i,*distances[i]}
        need(piece<=unseen,"Nonpartition")
        unseen -= piece
        widths = {d for j in piece for d in distances[j].values()}
        need(len(widths)<=1,"Nonuniform component")
        sizes.append((len(piece),max(widths,default=0)))
    return tuple(sorted(sizes))


def templates(model,anchored):
    # Source transitivity lets us use any first world. Check this reduction
    # independently over all world pairs after closing the predictions.
    axis, = model["roles"]
    worlds = complete(model["sources"])
    labels = model["classes"]
    shapes = Counter(parts(worlds[0],worlds[j],set(axis),anchored)
                     for j in range(1,len(worlds)) if labels[0]==labels[j])
    need(len(worlds)==len(labels) and shapes,"No ambiguity template")
    return sorted(shapes),[shapes[k] for k in sorted(shapes)]


def local_groups(sorted_rows,size,limit):
    # Sorted on the signed contrast. A window may cross old component cuts.
    lo = 0
    for hi,(v,i) in enumerate(sorted_rows):
        while v-sorted_rows[lo][0]>limit:
            lo += 1
        for before in combinations(range(lo,hi),size-1):
            yield tuple(sorted([sorted_rows[k][1] for k in before]+[i]))


def hop(rows,forms,split=FIRST):
    """One table per learned type of piece. Join compatible, disjoint pieces.
    The old split is imposed on the whole quartet, never on a single piece.
    """
    postings = {part:list(local_groups(rows,*part)) for f in forms for part in f}
    found = {}
    for k,template in enumerate(forms):
        for pieces in product(*(postings[t] for t in template)):
            if any(a==b and s>=t for a,b,s,t in
                   zip(template,template[1:],pieces,pieces[1:])):
                continue
            flat = sum(pieces,())
            if max(flat)<split or len(set(flat))!=len(flat):
                continue
            group = tuple(sorted(flat))
            found[group] = found.get(group,0)|(1<<k)
    return found,[dict(size=size,diameter=width,count=len(values))
                  for (size,width),values in sorted(postings.items())]


def route(tape,forms):
    before = digest(tape.words)
    levels,blocks = [],[]
    with tape.ordered():
        cursor = Walker(tape)
        for lo,hi in cursor.walk():
            blocks.append([tape.level(j) for j in range(lo,hi+1)])
            levels.extend((C*tape.x(j),2*tape.level(j)) for j in range(lo,hi+1))
        signed = [(-v,i+1) for v,i in reversed(levels)]+levels
        candidates,tables = hop(signed,forms)
    need(before==digest(tape.words),"Restoration failed")
    x = [0]*len(signed)
    for v,i in signed:
        x[i] = v
    return candidates,x,blocks,tables,before


def evidence(groups,n):
    h = sha256()
    counts = Counter()
    separate = 0
    for t,z in sorted(groups.items()):
        h.update(bytes(t))
        h.update(z.to_bytes(4,"little"))
        counts[z] += 1
        separate += len({i//2 for i in t})==len(t)
        need(groups.get(tuple(sorted(j^1 for j in t)))==z,"Mirror mismatch")
    return dict(sha256=h.hexdigest(),total=len(groups),distinct_levels=separate,
                masks=sorted(counts.items()),by_template=[sum(bool(z&1<<i) for z in groups.values())
                                                        for i in range(n)])


def forecast():
    ctx.threads = 1
    model = load(STUDY)["model"]
    seeds,tape = wave_tape()
    need(len(seeds)==76 and tape.first*2==FIRST,"Changed population")
    data = {}
    routes_by_task = {}
    for task in ("possible","sent"):
        forms,frequencies = templates(model,task=="sent")
        found,x,blocks,tables,sha = route(tape,forms)
        data[task] = dict(templates=forms,frequencies=frequencies,postings=tables,
                          forecast=evidence(found,len(forms)))
        routes_by_task[task] = found
    need(all(routes_by_task["possible"][t]&v==v for t,v in routes_by_task["sent"].items()),
         "Nonnested forecasts")
    files = (STUDY,PLAN,"reader243.py","train243.py","forecast243.py","blind_atoms242.py",
             "sample242.json","hop242.py","compass_hop.py","mera242.py","rivals242.py",
             "forecast240.py","forecast241.py","bound235.json","bound236.json")
    summary = dict(inputs=pins(*files),screens=data,old_islands=blocks,tape_sha256=sha,
                   signed_sha256=digest(encoded(x)),scale=C*T,all=comb(152,4)-comb(FIRST,4),
                   distinct_levels=16*(comb(76,4)-comb(FIRST//2,4)))
    return summary,x,routes_by_task


if __name__=="__main__":
    write = mode()
    result,_,_ = forecast()
    for task,record in result["screens"].items():
        print(task,record)
    save(FROZEN,encoded(result),write)
