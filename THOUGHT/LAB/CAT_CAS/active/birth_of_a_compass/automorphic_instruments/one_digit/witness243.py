"""Post-score audit. How much of the full census can independent swaps explain?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh witness243.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover disconnected ambiguity in anonymous four-row records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: calibrate a recorder on archived waves, holding all quartet outcomes back
"""
from collections import Counter
from itertools import combinations, permutations, product

from bound235 import load, pins
from common236 import feasible, overlap
from forecast241 import C, T
from forecast243 import FIRST, FROZEN, forecast
from gas243 import reference, motion
from grade243 import replay, verify_encoder, separated
from inspect240 import columns
from peel227 import digest, encoded, need, mode, save
from screen242 import near, source
from train243 import P, message


def local(data,t):
    """Give each piece only its own paired rows and pilot strips, positive sign.

    Two assignments use the same y -> pilot map. If they differ at every
    x on two rows, they change parity. On three rows they keep parity.
    """
    ax,ay,x,y,z = data
    layouts = tuple(permutations(t))
    def edge(i,j,k,l):
        v,w = overlap(x[i],ax[l]),overlap(y[j],ay[l])
        return v[0]<=v[1] and w[0]<=w[1] and feasible(v,w,z[k])
    possible = sent = False
    for pilots in layouts:
        u = dict(zip(t,pilots))
        def fits(p,a):
            return all(edge(i,j,u[j],l) for i,j,l in zip(t,p,a))
        legal = [p for p in layouts if any(fits(p,a) for a in layouts)]
        for p,q in combinations(legal,2):
            if all(i!=j for i,j in zip(p,q)):
                possible = True
                sent |= pilots==t and p==t
    return possible,sent


def assemble(data):
    """No four-row solver, predictions or outcomes. Use measured local boxes."""
    n = len(data[0])
    edges = sorted(near(data))
    adjacency = [set() for _ in range(n)]
    for i,j in edges:
        adjacency[i].add(j)
    triangles = [(i,j,k) for i,j in edges for k in sorted(adjacency[i]&adjacency[j])]
    groups = {key:{2:[],3:[]} for key in ("possible","sent")}
    for t in edges+triangles:
        for key,hit in zip(groups,local(data,t),strict=True):
            if hit:
                groups[key][len(t)].append(t)
    out = {}
    for key,parts in groups.items():
        masks = {}
        for bit,extensions in [(1,product(parts[3],((i,) for i in range(n)))),
                               (2,combinations(parts[2],2))]:
            for a,b in extensions:
                t = tuple(sorted(a+b))
                if len(set(t))==4 and t[-1]>=FIRST:
                    masks[t] = masks.get(t,0)|bit
        out[key] = masks
    return out,groups,[len(edges),len(triangles)]


def missing_detail(data,t,bit):
    """Identify the first association that reaches outside the x component."""
    legal = sorted(reference(data,t))
    for a,b in combinations(legal,2):
        if message(a)!=message(b):
            continue
        edges = motion(a,b)
        if (len(edges)==2)!=(bit==2):
            continue
        def foreign(i):
            return {i,*[k for pair in edges if i in pair for k in pair]}
        p,u = map(P.__getitem__,a)
        moved = [[t[i],t[p[i]],t[u[p[i]]]] for i in range(4)
                 if p[i] not in foreign(i) or u[p[i]] not in foreign(i)]
        return dict(rows=t,links=[a,b],changed_edges=sorted(edges),external=moved)
    raise ValueError("No witness for missing type")


def score(data,actual,assembled,groups,counts):
    result = {}
    for key,full in actual.items():
        guess = assembled[key]
        need(all(full.get(t,0)&v==v for t,v in guess.items()),"Invalid glued solution")
        records = []
        for bit,n in ((1,3),(2,2)):
            target = {t for t,m in full.items() if m&bit}
            built = {t for t,m in guess.items() if m&bit}
            lost = sorted(target-built)
            records.append(dict(size=n,parts=groups[key][n],assembled=len(built),
                                target=len(target),missing=len(lost),
                                example=missing_detail(data,lost[0],bit) if lost else None))
        result[key] = dict(tested=counts,pieces=records,assembled=len(guess),total=len(full),
                           missing=len(full.keys()-guess.keys()),hash=digest(encoded(sorted(guess.items()))))
    return result


def truth_table(case,data,frozen,x):
    t = tuple(case["quartet"])
    legal = reference(data,t)
    worlds = []
    levels = [i//2 for i in t]
    islands = [b for b in frozen["old_islands"] if len(b)>1]
    labels = [next(i+1 for i,g in enumerate(islands) if pair[0]//2 in g)
              for pair in case["pairs"]]
    for a,b in product((False,True),repeat=2):
        order = list(t)
        for yes,(i,j) in zip((a,b),case["pairs"]):
            if yes:
                order[t.index(i)],order[t.index(j)] = j,i
        link = (P.index(tuple(t.index(i) for i in order)),0)
        need(link in legal,"Swapped assignment absent")
        worlds.append(dict(swaps=[a,b],link=link,message=message(link),
                           same=message(link)==message((0,0))))
    need({q["link"] for q in worlds}==legal,"Example contains additional assignments")
    return dict(rows=t,levels=levels,nontrivial_islands=labels,
                estimates=[x[i]/frozen["scale"] for i in t],
                internal=[abs(x[i]-x[j])/frozen["scale"] for i,j in case["pairs"]],
                gap=case["gap"]/frozen["scale"],worlds=worlds)


def geographic(hits,frozen,x):
    blocks = frozen["old_islands"]
    home = {i:k for k,b in enumerate(blocks) for i in b}
    cap = max(d for form in frozen["screens"]["possible"]["templates"] for _,d in form)
    # Count only the predeclared strong witnesses. Reconstruct from actual
    # assignment pairs, retaining physical level sets and island pairs.
    catalog = {}
    for t,edges in hits:
        info = separated(t,edges,x,blocks,home,cap)
        if info:
            catalog[t] = info["island_ids"]
    return dict(distinct_unsigned=len({tuple(i//2 for i in t) for t in catalog}),
                distinct_island_pairs=len({tuple(sorted(v)) for v in catalog.values()}),
                hash=digest(encoded(sorted(catalog))))


def run(write):
    frozen,x,routes = forecast()
    labels,_ = verify_encoder(frozen)
    gas,refs = source("mixed")
    peak = max(abs(x[i]-C*v) for i,row in enumerate(refs) for v in row[0])
    from mera242 import ERR
    need(peak<=ERR*C,"Archived wave error")
    grade = load("grade243.json")
    output = dict(peak_error=peak/(C*T),inputs=pins("witness243.py","grade243.json",
                  "grade243.py","gas243.py",FROZEN,"forecast243.py","train243.py",
                  "inspect240.py","common236.py","screen242.py"))
    for tag,stress in (("nominal",False),("stress",True)):
        data = columns(gas,(7,),stress)
        assembled,groups,counts = assemble(data)
        report,actual = replay(frozen,x,routes,labels,stress)
        need(encoded(report)==encoded(grade[tag]),"Outcome changed")
        info = score(data,actual,assembled,groups,counts)
        sent = report["scores"]["sent"]
        info["example"] = truth_table(sent["example"],data,frozen,x)
        def two_switches():
            for t,m in actual["sent"].items():
                if not m&2 or actual["possible"][t]!=2:
                    continue
                for a in sorted(reference(data,t)):
                    if a!=(0,0) and message(a)==message((0,0)):
                        yield t,motion((0,0),a)
        info["strong"] = geographic(two_switches(),frozen,x)
        need(info["strong"]["hash"]==sent["strong_hash"],"Strong set mismatch")
        for k in assembled:
            s = info[k]
            print(tag,k,"pieces",[(len(p["parts"]),p["assembled"],p["target"])
                                    for p in s["pieces"]],"union",s["assembled"],s["total"])
        print(tag,info["strong"],info["example"])
        output[tag] = info
    save("witness243.json",encoded(output),write)


if __name__=="__main__":
    run(mode())
