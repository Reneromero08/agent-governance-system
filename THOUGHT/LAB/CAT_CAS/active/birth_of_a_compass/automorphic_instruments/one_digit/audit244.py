"""Audit the price of the target, including cases where no simple test survives.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit244.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a rank message from ambiguous pairs and certify its cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed four-packet recorder on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from collections import defaultdict
from itertools import combinations
from bound235 import load, pins
from fit244 import P, CUT, FIT, learn, wave, outside
from gas243 import reference
from grade244 import OUTPUT, tally, Event, Record
from inspect240 import columns
from peel227 import encoded, need, mode, save
from screen242 import source, near


def parity(v):
    return sum(i>j for i,j in combinations(v,2))%2


def signatures(code):
    """A message class on x -> pilot permutations, conditional on y -> pilot."""
    return [(parity(v),c) for v,c in zip(P,code,strict=True)]


def stabilizer(code):
    # An equal pair changing x forces all legal atom automorphisms to
    # preserve the x list. The two other lists may retain or trade roles.
    signatures_x = signatures(code)
    edges = [(i,j) for i,j in combinations(range(len(P)),2)
             if signatures_x[i]==signatures_x[j]]
    need(edges,"Singleton classes need a different symmetry test")
    index = {v:i for i,v in enumerate(P)}
    good = []
    for a in P:
        count = 0
        for b in P:
            # a here is the inverse x relabeling. b relabels the pilot.
            relabel = [signatures_x[index[tuple(b[v[i]] for i in a)]] for v in P]
            count += all(relabel[i]==relabel[j] for i,j in edges)
        good.append(count)
    # Swapping lists replaces b by b composed with the inverse y-to-pilot
    # map. That inverse can be arbitrary even if a and b stay fixed.
    fixed = len(P)*sum(good)
    swapped = len(P)**2*good.count(len(P))
    return dict(fixed=fixed,exchange=swapped,total=fixed+swapped,
                replies=len(P)*len(set(signatures_x)),pairs=len(P)*len(edges))


def audit_record(data,t):
    """Order reports directly. Use only the independent source-order solver."""
    local = range(len(t))
    x = sorted(local,key=lambda i:sum(data[2][t[i]]))
    pilot = sorted(local,key=lambda i:data[4][t[i]][0][1])
    truth = (0,0)
    bins = defaultdict(list)
    for p,u in sorted(reference(data,t)):
        v = tuple(pilot.index(P[u][P[p][i]]) for i in x)
        bins[u,parity(v)].append((v,(p,u)==truth))
    edges = set()
    for group in bins.values():
        for (a,i),(b,j) in combinations(group,2):
            if all(v!=w for v,w in zip(a,b)):
                l,r = sorted((P.index(a),P.index(b)))
                edges.add(Event(l,r,2,i or j))
    return sorted(edges)


def inspect(stress,grade,codes):
    rows,_ = source("mixed")
    data = columns(rows,(7,),stress)
    x,_ = wave(len(rows)//2)
    # Any double swap is a disjoint join of two local gas edges. No need
    # to borrow the original outcome shortlist, triple rules or learner.
    panel = sorted({tuple(sorted(a+b)) for a,b in combinations(near(data),2)
                    if len(set(a+b))==4})
    arrive = lambda r:r.rows[-1]//2
    all_rows = [Record(t,outside(t,x),events) for t in panel if (events:=audit_record(data,t))]
    stage = sorted(all_rows,key=arrive)
    old = [r for r in stage if r.rows[-1]<CUT]
    future = [r for r in stage if r.rows[-1]>=CUT]
    late = [r for r in future if r.rows[0]>=CUT]
    expected = grade["panels"]["historical"]["grades"]
    for k,stats in expected.items():
        counts = tally(future,codes[k])
        for target in counts:
            need(counts[target]["double"]==stats[target]["double"],"Double count mismatch")

    def graph(records,sender=False):
        return {(P[e.a],P[e.b]) for r in records for e in r.events if not sender or e.true_pair}
    def code_fails(r):
        return any(codes["outside"][e.a]==codes["outside"][e.b] for e in r.events)
    def unsigned(r):
        return tuple(i//2 for i in r.rows)
    def support(r):
        return any(e.true_pair for e in r.events)
    failed = [r for r in stage if code_fails(r)]
    underlying = {unsigned(r) for r in failed}
    cases = dict(old=graph(old),late=graph(late),all=graph(stage),truth_only=graph(stage,True),
                 omit_failed_levels_as_a_quartet=graph(r for r in stage if unsigned(r) not in underlying))
    for row in failed:
        cases["omit_"+"_".join(map(str,row.rows))] = graph(r for r in stage if r!=row)
    fits = dict(zip(cases,learn(list(cases.values())),strict=True))
    stats = {k:dict(edges=len(v["edges"]),bits=v["bits"],minimum=v["symbol_min"],
                    reads=v["reads"],clique=v["clique"],odd=v["odd_cycle"]) for k,v in fits.items()}
    previous = {}
    transitions = []
    for level in range(CUT//2,76):
        for r in (r for r in stage if arrive(r)<=level):
            for e in r.events:
                previous.setdefault((e.a,e.b),r.rows)
        transitions.append([level,len(previous)])
    distinct = [r for r in late if support(r) and len(set(unsigned(r)))==4]
    return dict(pair_joins=len(panel),fit=stats,trace=transitions,
                all_edges=sorted(previous),late_distinct_ids=len({unsigned(r) for r in distinct}),
                late_unsigned=len({unsigned(r) for r in late if support(r)}),
                late_edges=sorted(cases["late"]),new_edges=sorted(cases["late"]-cases["old"]),
                failed=[dict(rows=r.rows,edges=r.events,actual=support(r),
                             outside=r.outside) for r in failed],
                sources={e:[v.rows for v in stage if e in [(i.a,i.b) for i in v.events]]
                         for e in previous})


def controls(simple,formal):
    """A test of the distinction between no surviving comparison and no bit."""
    by_motion = defaultdict(set)
    for i,j in formal["edges"]:
        a,b = P[i],P[j]
        by_motion[tuple(b.index(k) for k in a)].add((a,b))
    groups = sorted(by_motion)
    sets = [list(s) for n in range(len(groups)+1) for s in combinations(groups,n)]
    graphs = [set().union(*(by_motion[q] for q in family)) for family in sets]
    ablations = []
    for family,m in zip(sets,learn(graphs),strict=True):
        ablations.append(dict(included=family,survivors=m["solutions"],bits=m["bits"],
                              reads=m["reads"],minimum=m["symbol_min"],clique=m["clique"]))
    # Rename the inputs, changing which comparisons are meaningful. A reader
    # always emitting one privileged pair cannot pass all 24 versions.
    def change(a,p):
        return tuple(a[k] for k in p)
    graphs = [{tuple(sorted((change(P[i],p),change(P[j],p)))) for i,j in simple["edges"]}
              for p in P]
    expected = set(map(tuple,simple["solutions"]))
    selections = []
    for p,m in zip(P,learn(graphs),strict=True):
        positions = {tuple(sorted((p[i],p[j]))) for i,j in m["solutions"]}
        need(positions==expected,"Non-equivariant surviving set")
        selections.append(m["reads"])
    return dict(families=ablations,relabel=selections)


def run(write):
    frozen,grade = load(FIT),load(OUTPUT)
    fits = {k:q["fit"] for k,q in frozen["models"].items()}
    fits["online"] = grade["online"]["final"]
    codes = {k:s["code"] for k,s in fits.items()}
    codes["base"] = [0]*len(P)
    groups = {k:stabilizer(v) for k,v in codes.items()}
    missing = {k:[[i,j] for i,j in fits["abstract"]["edges"] if v[i]==v[j]]
               for k,v in codes.items()}
    print("Group orders",[(k,d["total"]) for k,d in groups.items()])
    print("Unseparated abstract edges",[(k,len(e)) for k,e in missing.items()])
    result = {}
    for tag in ("nominal","stress"):
        check = inspect(tag=="stress",grade["evaluations"][tag],codes)
        sources = check.pop("sources")
        if tag=="nominal":
            need(check["all_edges"]==sorted(map(tuple,fits["online"]["edges"])),"Learned edges")
            need(check["trace"]==[[t["level"],t["edges"]] for t in grade["online"]["trace"]],
                 "Changes in the learned graph")
            for e in grade["online"]["examples"]:
                need(tuple(e["source"]) in sources[tuple(e["words"])],"Unsupported witness")
        print(tag,check["fit"],"failures",[r["rows"] for r in check["failed"]],flush=True)
        result[tag] = check
    extra = controls(fits["outside"],fits["abstract"])
    inputs = pins("audit244.py",FIT,OUTPUT,"reader244.py","fit244.py","grade244.py","gas243.py")
    save("audit244.json",encoded(dict(inputs=inputs,groups=groups,abstract_misses=missing,
                                     controls=extra,checks=result)),write)


if __name__=="__main__":
    run(mode())
