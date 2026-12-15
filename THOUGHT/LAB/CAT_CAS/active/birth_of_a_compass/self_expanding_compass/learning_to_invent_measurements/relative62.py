"""Post-grade experiment on the two panels beyond the four-bit bound.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: all compatible interventions, two previously scored failures, exact forecasts and work counts
CARRIER: catalytic_tape
REPRO: python -B relative62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign changes, capped three-site measurements and small enumerated games
"""
from collections import Counter,defaultdict
from itertools import combinations
from random import Random
import cmath
import sys
from source62 import require,fetch,seal,hashes
from local62 import (word,encode,translate,ranked,emit,load,READER,provenance,
                     interventions,topology,wiring)

LOCAL = "26dcd24347caad510a9af5c9be9638d92318cbfb45ed7f4473767abdeda83c29"


def phase(w,q):
    return (w&q).bit_count()


def bucket(W,f):
    parts = defaultdict(list)
    for w in W:
        parts[str(f(w))].append(w)
    return parts


def relative(w,rows,q):
    # One real dot product with every earlier measurement. Equivalent
    # to describing a configuration up to a global rotation and flip.
    return "".join(str((1,0,-1,0)[(phase(w,q)-phase(w,r))%4]) + "," for r in rows)


def criterion(parts):
    counts = list(map(len,parts.values()))
    return max(counts),sum(a*a for a in counts)


def candidates(W,Y,n,k,code,old,blocked,depth,c):
    # Transpose each available learned split, with the same balanced
    # color constraints as in the main study. No scan of all triples.
    m = n.bit_length()
    masks = [q&((1<<n)-1) for q in emit(code,m,k)]
    c.update(formed=len(masks),source_sites=len(masks)*((1<<m)-1))
    for p,q in ranked(masks,W,[Y[w] for w in W],c):
        answer = translate(n,W,[(p,q)],6208401+depth,blocked,old,c)
        if answer is not None:
            yield answer


def atlas(W,Y,n,k,code,old,blocked,legal,root,restricted,c,search=False,width=None):
    def visit(live,path):
        c["nodes_tree"] += 1
        if len(live)==1:
            return [Y[live[0]]]
        if len(path)==4:
            return None if search else [None]
        if not path:
            tail = visit(live,[root])
            return None if tail is None else [root,{"":tail}]
        if search:
            # An odd difference fixes a relative orientation. Until then
            # reflection identifies each future d-tuple with its negative.
            d = 4-len(path)
            anchored = any((phase(live[0],q)-phase(live[0],root))%2 for q in path)
            cap = 4**d if anchored else (4**d+2**d)//2
            if len(live)>cap:
                c["capacity_cut"] += 1
                return None
        if restricted=="sample":
            pool = [q for q in legal if q not in path]
            choices = Random(629503+len(path)).sample(pool,k*n.bit_length())
        elif restricted:
            choices = candidates(live,Y,n,k,code,old,blocked|set(path),len(path),c)
        else:
            choices = (q for q in legal if q not in path)
        options = []
        for q in choices:
            groups = bucket(live,lambda w:relative(w,path,q))
            score = criterion(groups)
            c.update(trial=1,cosines=len(live)*len(path))
            options.append((score,q,groups))
            if score[0]==1:
                break
        for _,q,groups in sorted(options,key=lambda a:a[0])[:width]:
            sub = {}
            for b,v in sorted(groups.items(),key=lambda a:-len(a[1])):
                child = visit(v,path+[q])
                if child is None:
                    break
                sub[b] = child
            else:
                return [q,sub]
        return None if search else [None]
    return visit(W,[])


def split(W,q,kind):
    def label(w):
        t = phase(w,q)
        if kind=="binary":
            return t%2
        if kind=="oriented":
            return t
        if kind=="fold":
            return min(t,4-t)
        raise ValueError(kind)
    return bucket(W,label)


def anchored(W,Y,legal,kind,first,d,c):
    # One calibrated observation, then ordinary parity probes. The
    # five-sign comparison spends a fifth contact instead of a blank.
    def search(live,left,path):
        c["nodes"] += 1
        if len(live)==1:
            return [Y[live[0]]]
        if len(live)>1<<left:
            return None
        best = []
        seen = set()
        for q in legal:
            if q in path:
                continue
            parts = split(live,q,"binary")
            sizes = criterion(parts)
            c.update(scores=1,parities=len(live))
            if len(parts)>1 and sizes[0]<=1<<(left-1):
                key = frozenset(map(tuple,parts.values()))
                if key not in seen:
                    seen.add(key)
                    best.append((sizes,q,parts))
        for _,q,parts in sorted(best,key=lambda x:x[0]):
            branches = {}
            for bit,sub in parts.items():
                subplan = search(sub,left-1,path|{q})
                if subplan is None:
                    break
                branches[bit] = subplan
            else:
                return [q,branches]
        return None

    if kind=="binary":
        return search(W,d,set())
    proposals = []
    for q in [first] if first else legal:
        classes = split(W,q,kind)
        c.update(scores=1,counts=len(W))
        proposals.append((criterion(classes),q,classes))
    for score,q,parts in sorted(proposals,key=lambda v:v[0]):
        if score[0]>1<<(d-1):
            break
        branches = {}
        for bit,sub in parts.items():
            subplan = search(sub,d-1,{q})
            if subplan is None:
                break
            branches[bit] = subplan
        else:
            return [q,branches]
    return None


def simulate(tree,W,Y,legal,kind,limit):
    # Independent complex-device replay. Index each site separately
    # rather than taking a population count on the planner's mask.
    def phasor(w,q):
        z = 1
        for i in range(q.bit_length()):
            if (w>>i)&(q>>i)&1:
                z *= 1j
        return z
    def integer(x):
        require(abs(x-round(x))<1e-8,"bad frame")
        return round(x)
    c = Counter()
    depths = []
    hit = set()
    for w in W:
        seen = set()
        for a in (0.0,.351,2.87,5.83):
            for sign in ((1,) if kind=="oriented" else (1,-1)):
                base = cmath.exp(1j*a)
                used = []
                values = []
                path = ()
                node = tree
                while len(node)>1:
                    q,child = node
                    require(q in legal and q not in used and len(used)<limit,"bad shot")
                    u = phasor(w,q)
                    z = base*(u if sign==1 else u.conjugate())
                    if kind=="relative":
                        symbol = "".join(str(integer((z*v.conjugate()).real))+"," for v in values)
                    elif used or kind=="binary":
                        symbol = str(int((u*u).real<0))
                    else:
                        anchor = z*base.conjugate()
                        if kind=="fold":
                            symbol = str(1-integer(anchor.real))
                        else:
                            symbol = str([1,1j,-1,-1j].index(complex(
                                integer(anchor.real),integer(anchor.imag))))
                    require(symbol in child,"missing branch")
                    used.append(q)
                    values.append(z)
                    path += (symbol,)
                    node = child[symbol]
                require(node==[Y[w]] or node==[None],"false answer")
                hit.add(path)
                seen.add((tuple(used),path,node[0]))
                c["replayed"] += 1
        require(len(seen)==1,"frame-sensitive path")
        c.update(dot_products=len(used)*(len(used)-1)//2 if kind=="relative" else 0)
        c.update(worlds=1,won=int(node[0] is not None),data=len(used),
                 blanks=int(kind in ("fold","oriented")),sites=3*len(used))
        depths.append(len(used))
    def leaves(node):
        return 1 if len(node)==1 else sum(leaves(child) for child in node[1].values())
    require(len(hit)==leaves(tree),"unreachable branch")
    c["worst"] = max(depths)
    return c


def test(j,row,gen,code,old):
    n,m,t,k,seed,y,h,runs = row
    wire = wiring(gen,n,m,t,seed)
    W = [w for sites in interventions(n,k) if word(w:=encode(sites),wire[:m])==y]
    Y = {w:word(w,wire[m:m+t]) for w in W}
    require(len(W)==h==len(set(Y.values())) and h>16,"wrong family")
    blocked = set(wire)
    legal = tuple(encode(a) for a in combinations(range(n),3) if encode(a) not in blocked)
    root = runs["learn"][0][0]
    cases = {}
    for arm in ("four","five","oriented_old","oriented","fold_old","fold","relative","inherited","inherited_plan","wide_plan"):
        c = Counter()
        limit = 5 if arm=="five" else 4
        if arm in ("relative","inherited","inherited_plan","wide_plan"):
            kind = "relative"
            result = atlas(W,Y,n,k,code,old,blocked,legal,root,arm.startswith("inherited"),c,arm.endswith("_plan"))
        else:
            kind = "binary" if arm in ("four","five") else arm.split("_")[0]
            first = root if arm.endswith("_old") else None
            result = anchored(W,Y,legal,kind,first,limit,c)
        report = simulate(result,W,Y,legal,kind,limit) if result else None
        cases[arm] = dict(search=c,tree=result,score=report)
        print(j,arm,result[0] if result else "-",dict(report or {}),dict(c) if arm.endswith("_plan") else "",flush=True)
    return dict(seed=seed,n=h,first=root,cases=cases)


def run(mode,dev=False):
    code,old,key = (238,0x9b66,READER) if dev else load()
    results,tag = fetch("local62")
    packet,digest = fetch("trees62")
    require(tag==LOCAL and results["receipts"]==digest and packet["reader"]==key==READER and
            packet["inputs"]==provenance(),"history drift")
    records = {}
    gen = topology()
    for j,(row,grade) in enumerate(zip(packet["logs"],results["cases"],strict=True)):
        if grade["learn"]["forced"]==0:
            records[str(j-2)] = test(j-2,row,gen,code,old)
    require(len(records)==2,"eligible cases")
    if not dev:
        seal("relative62",dict(reader=key,local=LOCAL,inputs=hashes("relative62.py"),records=records),mode)


if __name__=="__main__":
    run(sys.argv[1])
