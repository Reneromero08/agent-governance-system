"""Fit a compressed model from the controller's own counterfactual purchase bills.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
"""
from itertools import product

from cost_pilot import character,check,measure,pilot,plan,votes

STOPS = ("unique","wiring","first","all")
JOIN = ("first","any","all")
SHAPES = ("unit","prefix","reverse")
FAMILIES = list(product((1,2,3),SHAPES,range(1,5),range(1,7)))


def terms(program,r):
    _,f,_ = program
    axis,kind,base,ratio = FAMILIES[f]
    out = []
    for i in range(r):
        d = {"unit":1<<i,"prefix":(2<<i)-1,"reverse":1<<(r-1-i)}[kind]
        freq = d*(int(bool(axis&1))+(int(bool(axis&2))<<r))
        out.append((freq,base*ratio**(r-i-1)))
    return out


def agree(mode,bits):
    return {"first":bits[0],"any":any(bits),"all":all(bits)}[mode]


def prediction(program,r,ts):
    return sum(2*w for d,w in terms(program,r)
               if agree(JOIN[program[2]],[not character(t,d) for t in ts]))


def learn(inherited):
    probes,measurements = [],[]
    bills = [[0,0] for _ in STOPS]
    work = 0
    for r in (1,2,3):
        tree = plan(r,inherited)
        work += tree["compared"]
        probes.append(pilot(r,tree))
        if r>2:
            continue
        for ts in product(range(4**r),repeat=2):
            ys = votes(4**r,ts)
            obs = [measure(tree,ys,k) for k in STOPS]
            for i,(paid,errors) in enumerate(obs):
                bills[i][0] += errors
                bills[i][1] += paid
            measurements.append((r,ts,tree["total"],obs))
    stop = min(range(len(STOPS)),key=bills.__getitem__)
    check(not bills[stop][0] and bills[stop][1]<bills[0][1],"No safe saving")
    matches = []
    for j,f in enumerate(FAMILIES):
        for row in probes:
            terms_j = terms((stop,j,0),row["rank"])
            expected = sorted([(0,sum(v for _,v in terms_j))]+terms_j)
            if expected!=row["coefficients"]:
                break
        else:
            matches.append(j)
    valid = []
    for j,mode in product(matches,range(len(JOIN))):
        trial = stop,j,mode
        if all(prediction(trial,r,ts)==total-obs[stop][0] for r,ts,total,obs in measurements):
            valid.append(trial)
    check(valid,"No exact explanation")
    return dict(winner=valid[0],ties=valid,stoppers=bills,selected=STOPS[stop],
                forms=len(FAMILIES),single=matches,development=probes,
                searches=work,pairs=measurements,decoder=FAMILIES[valid[0][1]],
                bundling=JOIN[valid[0][2]])


def natural(r):
    return [1<<i for i in range(r)]


def span(basis):
    out = [0]
    for d in basis:
        out += [x^d for x in out]
    return out


def coordinates(program,r,ts,reorder=False):
    # Only the extrapolated model is consulted. Rank physical
    # directions by gain and keep independent columns.
    marks = terms(program,r)
    basis = [None]*r
    check({d for d,w in marks}==set(natural(r)),"Unsupported model for independent columns")
    pool = natural(r) if reorder else range(1,1<<r)
    blocked = {0}
    costs = 0
    for d,weight in sorted(marks,key=lambda p:-p[1]):
        values = []
        for k in pool:
            if k in blocked:
                continue
            costs += 1
            yes = agree(JOIN[program[2]],[not character(t,k) for t in ts])
            values.append((-int(yes)*weight,k))
        _,v = min(values)
        basis[d.bit_length()-1] = v
        blocked |= {v^x for x in blocked}
    check(len(blocked)==1<<r,"Singular frame")
    return basis,costs


def pullback(r,ts,basis):
    return [sum(character(g,t)<<j for j,g in enumerate(basis+[k<<r for k in basis]))
            for t in ts]


if __name__=="__main__":
    data = learn((20,0))
    print({k:v for k,v in data.items() if k not in ("development","pairs")})
