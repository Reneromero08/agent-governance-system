"""Falsify shortcuts, check the control interventions and isolate a lost guarantee.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit245.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize shared measurements to schedule a zero-error rank code
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from functools import lru_cache
from importlib.util import module_from_spec,spec_from_file_location
from itertools import combinations,product
from collections import defaultdict

from bound235 import load,pins
from codes245 import book,mask,obstruction,parity
from forecast245 import OUT,frozen
from gas243 import packed,ranked
from grade245 import GRADE
from inspect240 import columns
from peel227 import HERE,need,digest,encoded,mode,save
from reader245 import predict
from reader244 import fit
from screen242 import source,near
from train245 import FILE,features,public,oracle,isolated,lesson_rows,CUT,P,BUDGET

AUDIT = "audit245.json"
PEER = "../../neon_compass_aids/knowability_bridge/compass_primon243_self_expanding.py"
PEER_SHA = "10700d80217bb34304e6c29eadcc8797b874514d4ce336493148703124a71b1f"


def peer_control():
    need(digest((HERE/PEER).read_bytes())==PEER_SHA,"Peer evidence changed")
    spec = spec_from_file_location("neon26a",HERE/PEER)
    neon = module_from_spec(spec)
    spec.loader.exec_module(neon)
    classes = defaultdict(list)
    for a,b in combinations(P,2):
        if parity(a)==parity(b) and all(x!=y for x,y in zip(a,b)):
            classes[tuple(b.index(i) for i in a)].append((a,b))
    out = []
    for motions in combinations(sorted(classes),2):
        tasks = [e for m in motions for e in classes[m]]
        records = [dict(no_triple=False,sent_pairs=[(a,b,True)],poss_pairs=[(a,b,True)])
                   for a,b in tasks]
        def failures(fn):
            return neon.evaluate_code_on_records(records,fn)["all_poss_dbl_remaining"]
        scores = [failures(lambda w:w[i]<w[j]) for i,j in neon.EDGES4]
        solution = fit(4,tasks)
        code = dict(zip(P,solution["code"],strict=True))
        need(min(scores)>0 and failures(code.get)==0 and solution["bits"]==1,"Motion control")
        groups = {}
        for name,encoder in (("compiled",lambda v:(parity(v),code[v])),
                             ("first",lambda v:(parity(v),v[0]<v[1]))):
            def ok(p):
                def image(v):
                    return encoder(tuple(v[i] for i in p))
                return all((encoder(v)==encoder(w))==(image(v)==image(w)) for v,w in combinations(P,2))
            exact = sum(map(ok,P))
            try:
                group = neon.tier1_symmetry_closure_s4(encoder,name)
                groups[name] = dict(exact=exact,generated=group["discovered_group_order"])
                need(exact==groups[name]["generated"],"Group size")
            except AssertionError as ex:
                groups[name] = dict(exact=exact,peer_assertion=str(ex))
        out.append(dict(motions=motions,scores=scores,reads=solution["reads"],
                        bits=solution["bits"],missed=failures(code.get),groups=groups))
    return out


def choices(model,table):
    # All ordered positive gaps with equal tolerance are monotone. The
    # outermost test forces all others. The two triple tests imply the
    # corresponding endpoint tests. Validate every remaining pattern.
    def ends(f):
        return f.index(1),f.index(-1)
    pairs = list(map(ends,model["atoms"]))
    valid = {}
    for k,g in table.items():
        on = {p for j,p in enumerate(pairs) if k>>j&1}
        if any(i<=a<b<=j and (a,b) not in on for i,j in on for a,b in pairs):
            continue
        valid[k] = book(g)["bits"]
        # Test every single-coordinate refinement with two bits.
        if valid[k]<=2:
            need(all(all(P[u][j]!=P[v][j] for u,v in g) for j in (1,2)),"Middle coordinate")
    seen = {int(k) for k in load(OUT)["books"]}
    need(set(valid)==seen,"Monotone patterns do not match archive")
    indispensable = []
    for j,p in enumerate(pairs):
        u,v = next((u,v) for u,v in combinations(sorted(valid),2)
                   if u^v==1<<j and valid[u]!=valid[v])
        indispensable.append(dict(slot=p,patterns=(u,v),widths=(valid[u],valid[v])))

    @lru_cache(None)
    def tree(patterns):
        if len({valid[i] for i in patterns})==1:
            return 0,valid[patterns[0]]
        options = []
        for j in range(len(pairs)):
            left = tuple(i for i in patterns if not i>>j&1)
            right = tuple(i for i in patterns if i>>j&1)
            if left and right:
                a,b = tree(left),tree(right)
                options.append((1+max(a[0],b[0]),[pairs[j],a[1],b[1]]))
        return min(options,key=lambda o:o[0])
    worst,plan = tree(tuple(sorted(valid)))
    return dict(patterns=valid,critical=indispensable,worst=worst,tree=plan)


def remeasure(model,edges):
    checks = 0
    for radii in [(0,0,0),(2,0,0),(0,1,2),(1,2,3),(5,3,7)]:
        d = 2*sum(radii)
        for a,b,c in product(sorted({1,max(1,d-1),max(d,1),d+1}),repeat=3):
            for scale,shift in [(1,0),(17,999),(10**24,-10**30)]:
                x = [shift+scale*u for u in (0,a,a+b,a+b+c)]+[scale*u for u in radii]
                need(predict(model,x)==oracle(x,edges),"Boundary error")
                checks += 1
    return checks


def witness(data,centers,models,tables,grade):
    def describe(t):
        f = features(centers,t)
        i,j = (mask(m,f) for m in models)
        s = ranked((0,0),t,packed(data,t)[1])
        return dict(rows=t,x=sorted(centers[r] for r in t),x_pilot=[P[s[1]][k] for k in P[s[0]]],
                    y_pilot=P[s[1]],bits=book(tables[0][i])["bits"],patterns=[i,j])
    # Match the original 244 trigger on both permutations with no level reuse.
    t = (28,32,54,106)
    need(any(list(t)==q["rows"] for q in grade["heavy"]),"Lost example")
    paid = describe(t)
    order = [r for r in sorted(range(len(centers)),key=centers.__getitem__)
             if r//2 not in {k//2 for k in t}]
    target = ranked((0,0),t,packed(data,t)[1])
    coordinates = (([sum(iv) for iv in data[3]],P[target[0]]),
                   ([z[0][1] for z in data[4]],paid["x_pilot"]))
    # Search in x order and reject incompatible prefixes immediately.
    def search(prefix,remaining):
        j = len(prefix)
        if j==4:
            yield tuple(sorted(prefix))
            return
        for p,k in enumerate(remaining):
            if any(k//2==i//2 for i in prefix):
                continue
            if all((col[i]<col[k])==(rank[q]<rank[j]) for col,rank in coordinates
                   for q,i in enumerate(prefix)):
                yield from search(prefix+[k],remaining[p+1:])
    free = next((describe(u) for u in sorted(search([],order)) if not describe(u)["bits"]),None)
    need(free,"No comparison witness")
    need(all(free[k]==paid[k] for k in ("x_pilot","y_pilot")),"Not the same ranks")
    return [free,paid]


def missed(data,centers,models,tables):
    # A counterfactual at shared x only. Show explicit common packet
    # centers. These are not asserted to equal any archived pilot.
    eligible = [p for p in near(data) if p[0]>=CUT]
    for t in sorted({tuple(sorted(a+b)) for a,b in combinations(eligible,2)}):
        if len({i//2 for i in t})!=4:
            continue
        f = features(centers,t)
        i,j = (mask(m,f) for m in models)
        a,b = tables[0][i],tables[1][j]
        if a==b:
            continue
        code = book(b)["code"]
        for u,v in sorted(a-b):
            if code[u]!=code[v]:
                continue
            r = sum(BUDGET)
            common = [max(f[P[u].index(k)],f[P[v].index(k)])-r for k in range(4)]
            need(all(abs(f[l]-common[w[l]])<=r for w in (P[u],P[v]) for l in range(4)),
                 "Unsupported rival")
            return dict(rows=t,x=sorted(centers[k] for k in t),same_symbol=code[u],
                        words=[P[u],P[v]],patterns=[i,j],common=common,public_bits=book(a)["bits"])
    raise ValueError("No passive counterexample")


def audit():
    edges,models,tables = frozen()
    gas,_ = source("mixed")
    data = columns(gas,(7,),False)
    x = public(data)
    renamed = isolated(lesson_rows(x[:CUT])[0],edges,"Study245/rename")
    check = obstruction(renamed["active"],edges)
    need(check["ok"] and renamed["layout"]!=load(FILE)["fit"]["layout"],"Rename control")
    controls = peer_control()
    cert = choices(models[0],tables[0])
    result = dict(inputs=pins(FILE,OUT,GRADE,PEER,"audit245.py"),peer=controls,price=cert,
                  renamed=dict(check=check,layout=renamed["layout"],queries=renamed["queries"]),
                  boundary=remeasure(models[0],edges),exposed=missed(data,x,models,tables),
                  twins=witness(data,x,models,tables,load(GRADE)["results"]["nominal"]))
    print("Renamed",result["renamed"],"Boundary settings",result["boundary"])
    print("Width tree",cert["worst"],cert["tree"])
    print("Twins",result["twins"],"passive failure",result["exposed"])
    print("Peer",controls)
    return result


if __name__=="__main__":
    write = mode()
    save(AUDIT,encoded(audit()),write)
