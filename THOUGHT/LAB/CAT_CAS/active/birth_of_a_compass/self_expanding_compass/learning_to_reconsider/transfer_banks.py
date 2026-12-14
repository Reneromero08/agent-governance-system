"""Prospective cases. Orientation-absent observations never identify a global sign.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
from itertools import combinations
from random import Random
from importlib.util import spec_from_file_location,module_from_spec
from archive import check,HERE,digest

SOURCE = HERE.parents[1]/'discovery_law'/'independent.py'
PIN = 'dde10f950c8f38158d827dfa49e8003eabfd09f617bd74be08ab1c1205d68419'


def signed():
    check(digest(SOURCE.read_bytes())==PIN,'Signed group changed')
    spec = spec_from_file_location('literal_frames',SOURCE)
    library = module_from_spec(spec)
    spec.loader.exec_module(library)
    return library


def observations(rows,width,rng):
    rng.shuffle(rows)
    t = [[int(j in x) for x in rows] for j in range(width)]
    rng.shuffle(t)
    return t


def transfer():
    # At most two taps active on this graph, with a high rate of overlap.
    for n in (32,64,128,256,512,1024):
        for i in range(4):
            rng = Random(810977+i+37*n)
            w = int(n**.5)*(2+i)
            rows = rng.sample(list(combinations(range(w),2)),n)
            yield 'edges',n,i,observations(rows,w,rng),(n-1).bit_length()
    # Every row is a placement of a connected shape on a two-dimensional torus.
    for side in (4,8,16,32):
        for i,shape in enumerate((((0,0),(0,1),(1,0)),((0,0),(1,0),(2,0),(1,1)))):
            rng = Random(714338+side*17+i)
            rows = [tuple(((x+a)%side)*side+(y+b)%side for a,b in shape)
                    for x in range(side) for y in range(side)]
            n = side**2
            yield 'lattice',n,i,observations(rows,n,rng),(n-1).bit_length()
    # Use the Lab's independently implemented signed permutations. The
    # adapter exposes a binary question for each signed coordinate and
    # allows logical unions of these questions in a single measurement.
    geometry = signed()
    for dim in (3,4,5):
        group = geometry.group(dim)
        rng = Random(519931+dim)
        rng.shuffle(group)
        for i,n in enumerate((1<<(len(group).bit_length()-1),len(group))):
            chosen = group[:n]
            t = [[int(x[j]==symbol) for x in chosen] for j in range(dim)
                 for symbol in range(-dim,dim+1) if symbol]
            rng.shuffle(t)
            yield 'frames',n,i,t,(n-1).bit_length()
    # Conjugation is unchanged for f and -f. Full identification must fail.
    for dim in (3,4):
        group = geometry.group(dim)
        inv = [geometry.inverse(f) for f in group]
        seed = Random(741997+dim)
        t = []
        for probe in seed.sample(group,5):
            values = geometry.replies(probe,group,inv)
            for j in range(dim):
                for symbol in range(-dim,dim+1):
                    if symbol:
                        t.append([int(row[j]==symbol) for row in values])
        index = {f:j for j,f in enumerate(group)}
        check(all(c[i]==c[index[tuple(-v for v in f)]]
                  for i,f in enumerate(group) for c in t),'Unexpected orientation')
        yield 'conjugation',len(group),dim,t,(len(group)-1).bit_length()+2
    # Independent small feasibility oracle covers all legal OR probes.
    for n in (8,12,16):
        for i in range(8):
            rng = Random(911278+n*13+i)
            width = 5+i%3
            codes = rng.sample(range(1<<width),n)
            t = [[(x>>j)&1 for x in codes] for j in range(width)]
            yield 'small',n,i,t,(n-1).bit_length()
