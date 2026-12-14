"""Independent reconstruction of possible associations from two public Picard readings.

FRAME: bridge
CONSTRUCTION INPUTS: public measured lists and interval budgets from the other case owner
VERIFICATION INPUTS: the owner's stored collision graph only after packing the proposed histories
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from fractions import Fraction as Q
from itertools import permutations,product
from functools import lru_cache
import json
from evidence import ROOT,digest,check,ident

BANK = ROOT.parents[1]/'automorphic_instruments'/'one_digit'
PINS = {
    'pilot238.json':'3ff2cf020109d80dd9dabb84c76b58b8f13a1da789b35e5c039cd02a9b0b84b8',
    'bound235.json':'febbcebc610dc74a3353847079ead5682d76e33a968908f8cc0c40f77b4bcbf9',
    'bound236.json':'0af98390c45287341e303f959b19487e916ec99492261ad9f08de121427e0b1e',
    'colour238.json':'57df4d4448bc56d776010f815d5a62765631c70b2ece704b7b709a35189b8a8d',
}
N = range(3)
PERMS = list(permutations(N))
UNIT = 10**12


def load(name):
    raw = (BANK/name).read_bytes()
    check(digest(raw)==PINS[name],'Changed case owner')
    return json.loads(raw)


def observe(row,stress):
    delta = []
    for l,r in zip(row[::2],row[1::2],strict=True):
        adj = ((l>r)-(l<r))*1898000000 if stress else 0
        delta.append(l-r-adj)
    return delta


def axes(raw,reader,stress):
    width = 4*UNIT
    def measured(row):
        x,*ys = observe(row,stress)
        site = reader['x']['high']
        center = round(Q(x*site['q'],2*10**14))
        half = site['ceiling']*10**6
        low,high = -width,width
        for depth,level in enumerate(reader['y'][:3],1):
            # Each successive instrument weights only its prefix (1,2,3).
            value = round(Q(sum(a*b for a,b in zip(ys[:depth],level['weights'],strict=True)),2*10**14))
            low,high = max(low,value-level['cap']),min(high,value+level['cap'])
        check(low<=high,'Unphysical interval')
        return ((max(-width,center-half),min(width,center+half)),(low,high))
    return list(map(measured,raw))


@lru_cache(maxsize=8192)
def feasible(x,y,strips):
    # Intersect the x interval with every lower/upper constraint
    # after eliminating y. Rational endpoints include equality.
    lo,hi = x
    lines = ((0,y[0]*UNIT,y[1]*UNIT),)+strips
    for (a,l,_),(b,_,u) in product(lines,repeat=2):
        if b>a:
            hi = min(hi,Q(u-l,b-a))
        elif a>b:
            lo = max(lo,Q(l-u,a-b))
        elif l>u:
            return False
    return lo<=hi


def ranks(values):
    check(len(set(values))==3,'Tied packet ranks')
    return sorted(N,key=values.__getitem__)


def catalog(row,readers,opts,stress):
    a,x,y,measurements = row
    ref = axes(a,readers[0],stress)
    # The second instrument publishes the two axes in separate lists.
    # Align the input layout only. All six associations are still tried.
    scan = axes([u+v for u,v in zip(x,y,strict=True)],readers[1],stress)
    first,second = zip(*scan,strict=True)
    bands = []
    for d,raw in zip((opts[0],opts[5]),measurements,strict=True):
        values = [round(Q(observe(t,stress)[0]*d['q'],2*10**14)) for t in raw]
        bands.append([(d['c'],UNIT*(z-d['cap']),UNIT*(z+d['cap'])) for z in values])
    def clip(x,y,sign):
        l,h = y if sign==1 else (-y[1],-y[0])
        return max(l,x[0]),min(h,x[1])
    records = set()
    for sign,p,q in product((1,-1),PERMS,PERMS):
        rects = [(clip(first[i],ref[q[i]][0],sign),
                  clip(second[p[i]],ref[q[i]][1],sign)) for i in N]
        if any(l>h for rect in rects for l,h in rect):
            continue
        choices = [[u for u in PERMS if all(feasible(*rects[i],(col[u[i]],)) for i in N)]
                   for col in bands]
        for s,t in product(*choices):
            if all(feasible(*rects[i],(bands[0][s[i]],bands[1][t[i]])) for i in N):
                records.add((p,s,t))
    check(records,'No feasible link')
    if len({r[0] for r in records})==1:
        return {}
    order = ranks([l+h for l,h in second])
    indices = [ranks(col) for col in bands]
    output = {}
    for p,s,t in sorted(records):
        message_inputs = tuple(PERMS.index(tuple(z.index(u[p.index(i)]) for i in order))
                               for z,u in zip(indices,(s,t),strict=True))
        label = PERMS.index(p)
        check(output.setdefault(message_inputs,label)==label,'Unresolvable rank')
    return output,ident([ref,first,second,bands])


def panel(stress):
    rows = load('pilot238.json')['rows']['picard']
    readers = load('bound235.json')['readers']
    options = load('bound236.json')['options']
    # The receiver knows the measured catalogue. The sender can see
    # only the pair of permutations. The learner sees the possible
    # associations across all public cases, never the true assignment.
    result = {}
    cases = []
    for k,row in enumerate(rows):
        entry = catalog(row,readers,options,stress)
        if not entry:
            continue
        choices,context = entry
        cases.append(k)
        for v,y in sorted(choices.items()):
            result.setdefault(v,[]).append((0,1,0,y,0,context,0))
    return sorted(result.items()),cases,len(rows)
