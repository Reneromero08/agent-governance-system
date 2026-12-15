"""No planted answer enters the search. Only the whole residual family is public.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from collections import Counter,defaultdict
from importlib.util import spec_from_file_location,module_from_spec
from itertools import combinations
from random import Random
from source63 import HERE,pin,require,parent
from transfer61 import topology,SHA
from transfer62 import wiring,encode,word
from instrument63 import design

PORTS = HERE.parents[1]/"discovery_law"/"independent.py"
GROUP = "dde10f950c8f38158d827dfa49e8003eabfd09f617bd74be08ab1c1205d68419"


def sources():
    require(pin(PORTS)==GROUP,"four-port source")
    return dict(atlas=GROUP,triple=SHA,legacy=parent.hashes("local62.py","transfer62.py"))


def residual(rows,y,n,k,c):
    # Work in the affine nullspace of the public openings. A triangular
    # basis generates all possible worlds. Check sparsity after each draw.
    pivots = {}
    for j,x in enumerate(rows):
        b = y>>j&1
        while x:
            p = x.bit_length()-1
            if p not in pivots:
                pivots[p] = (x,b)
                break
            r,v = pivots[p]
            x ^= r
            b ^= v
            c["eliminate"] += 1
        require(x or not b,"inconsistent opening")
    free = [p for p in range(n) if p not in pivots]
    back = sorted(pivots.items())
    def expand(x):
        for p,(r,b) in back:
            x |= (b^((r&x).bit_count()&1))<<p
        return x
    origin = expand(0)
    series = [origin]
    for p in free:
        shift = origin^expand(1<<p)
        series += [x^shift for x in series]
    c.update(candidates=len(series),rank=len(back),expand=(1+len(free))*len(back),
             toggles=len(series)-1)
    return sorted(x for x in series if x.bit_count()<=k)


def sparse(gen,n,m,k,seed,deck_seed):
    wire = wiring(gen,n,m,12,seed)
    y = word(encode(Random(seed+71291).sample(range(n),k)),wire[:m])
    c = Counter(opened=m)
    W = residual(wire[:m],y,n,k,c)
    require(W,"empty family")
    deck,draws = design(n,set(wire),deck_seed)
    c.update(draws=draws)
    return n,W,deck,4,dict(c),[wire,m,k,y]


def ports():
    require(pin(PORTS)==GROUP,"prior")
    spec = spec_from_file_location("four63",PORTS)
    g = module_from_spec(spec)
    spec.loader.exec_module(g)
    maps = g.group(4)
    backs = list(map(g.inverse,maps))
    inputs = [(1,1,1,1)]+[tuple(-1 if i==j else 1 for i in range(4)) for j in range(3)]
    # A site is the negative sign of one port on a public input.
    records = [encode(4*j+i for j,v in enumerate(inputs)
                      for i,x in enumerate(g.act(m,v)) if x<0) for m in maps]
    require(len(set(records))==len(maps)==384,"atlas injection")
    r = Random(63312021)
    order = r.sample(range(16),16)
    encoded = [encode(order[i] for i in range(16) if w>>i&1) for w in records]
    pending = {6,12,24,32,48}
    for j in r.sample(range(len(maps)),len(maps)):
        bins = defaultdict(list)
        # Same public conjugation as the original four-port atlas.
        for answer,w in zip(g.replies(maps[j],maps,backs),encoded,strict=True):
            bins[answer].append(w)
        if len(bins) not in pending:
            continue
        pending.remove(len(bins))
        for i,(reply,W) in enumerate(sorted(bins.items())):
            require(all((x^65535) in W for x in W),"lost opposite map")
            r.shuffle(W)
            deck,draws = design(16,set(),63319600+100*j+i)
            yield "ports",16,W,deck,4,dict(opened=1,draws=draws,candidates=384),[j,reply,order]
        if not pending:
            break
    require(not pending,"missing class")
    r.shuffle(encoded)
    deck,draws = design(16,set(),63383400)
    yield "whole",16,encoded,deck,6,dict(opened=0,draws=draws,candidates=384),[-1,[],order]


def problems():
    gen = topology()
    for i in range(64):
        yield "old",*sparse(gen,19,10,5,62726100+i,63503000+i)
    for n in (20,21):
        for i in range(48):
            item = sparse(gen,n,11,6,63420800+n*100+i,63457100+n*100+i)
            yield "new"+str(n),*item
            if n==20:
                _,W,deck,d,bill,info = item
                yield "thin",n,W,deck[:10],d,bill,info
                if len(W)>1:
                    delta = min((a^b for a,b in combinations(W,2)),key=lambda x:(x.bit_count(),x))
                    quiet = [q for q in deck if (encode(q)&delta).bit_count()%2==0]
                    require(len(quiet)>=5,"thin negative")
                    yield "silent",n,W,quiet,d,dict(bill,adversary=len(W)*(len(W)-1)//2),info
    yield from ports()
