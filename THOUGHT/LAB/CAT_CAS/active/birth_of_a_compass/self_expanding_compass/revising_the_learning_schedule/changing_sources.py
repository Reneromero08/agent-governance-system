"""Draw changing clocks and measurement banks in the instrument process before accepting an order.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from random import Random

import networkx as nx

from records import LIMIT,check,ident
from fixture import binary,mix,responses,catalogue


def routes(rng,scale,k):
    # Independent graph construction. Order physical edges by distance
    # from a random root and group genuine five-edge routes spatially.
    check(nx.__version__=="3.6.1","Unexpected topology library")
    g0 = nx.frucht_graph() if not scale else nx.florentine_families_graph()
    g0 = nx.convert_node_labels_to_integers(g0)
    factor = 4
    g = nx.Graph()
    fresh = len(g0)
    for a,b in g0.edges:
        nx.add_path(g,[a,*range(fresh,fresh+factor-1),b])
        fresh += factor-1
    check(nx.girth(g)>10,"A five-edge path may be ambiguous")
    d = nx.single_source_shortest_path_length(g,rng.randrange(len(g)))
    edges = sorted(g.edges,key=lambda e:(d[e[0]]+d[e[1]],rng.random()))
    addresses = {frozenset(e):i for i,e in enumerate(edges)}
    banks = mix([(1<<a)|(1<<b) for a,b in edges],len(g),rng)
    paths = []
    for a in g:
        for b,path in nx.single_source_shortest_path(g,a,cutoff=5).items():
            if a<b and len(path)==6:
                taps = sum(1<<addresses[frozenset(e)] for e in zip(path,path[1:]))
                paths.append((sum(d[t] for t in path),rng.random(),taps))
    ordered = [z for _,_,z in sorted(paths)]
    return banks,[ordered[i*len(paths)//k:(i+1)*len(paths)//k] for i in range(k)]


def tasks(stage):
    counts = {"fit":(8,6,2,0),"validate":(5,5,2,0),"first":(12,6,2,2),"second":(12,6,2,2)}[stage]
    domains = ["binary"] if stage in ("fit","validate") else ["binary","graph"]
    result = [(stage,d,kind,i) for d in domains for kind,n in
              zip(("steady","change","redraw","blind"),counts,strict=True) for i in range(n)]
    Random(90265+len(result)+(stage=="second")).shuffle(result)
    return result


def generate(stage,domain,kind,i):
    scale = int(stage=="second")
    dev = stage in ("fit","validate")
    seed = 92403617+100000*("fit","validate","first","second").index(stage)+(
        10000*(domain=="graph"))+1000*("steady","change","redraw","blind").index(kind)+i
    rng = Random(seed)
    k = 2+i%3
    if domain=="binary":
        width = 22+2*(i%6) if dev else (50,64)[scale]
        bank,pools = binary(rng,width,k)
    else:
        check(not dev and domain=="graph","Development leak")
        bank,pools = routes(rng,scale,k)
    if kind=="blind":
        pools = [pools[0][:] for _ in pools]
    cut = [rng.randrange(7380,8590),rng.randrange(11000,12550)] if kind=="change" else []
    delay = (21,48,94,176)[(i//3)%4] if kind!="change" else (34,138)[i//3]
    labels,targets = [],[]
    state = rng.randrange(k)
    for step in range(LIMIT):
        if kind=="redraw" or (cut and cut[0]<=step<cut[1]) or rng.randrange(delay)==0:
            state = rng.randrange(k)
        labels.append(state)
        targets.append(rng.choice(pools[state]))
    mapping = {t:responses(len(bank),t) for t in sorted(set().union(*pools))}
    x,y = catalogue(len(bank))[-2:]
    return dict(bank=bank,pools=pools,state=labels,placements=targets,seed=seed,cut=cut,delay=delay,
                mapping=mapping,rows=[mapping[t] for t in targets],cost=x+y,
                stamp=ident([bank,pools,labels,targets]))
