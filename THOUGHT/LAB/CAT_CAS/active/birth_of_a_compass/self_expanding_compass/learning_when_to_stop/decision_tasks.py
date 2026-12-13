"""Construct public router tasks, diagnose the domain of the predictor and choose frames.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
"""
from random import Random

from cost_pilot import character,check,states
from introspect_cost import STOPS,coordinates,natural,prediction,pullback,span
from continuation_device import public
from reader_bank import words_for


def seeds(r):
    return [913000000+10000*r+i for i in range(4)]


def axis(spec,x):
    kernel = spec["kernel"]
    return sum(character(kernel[d],x)<<j for j,d in enumerate(natural(spec["rank"])))


def request(seed,spec,width):
    r = spec["rank"]
    rng = Random(seed+101089*width)
    options = sorted(set(range(1024))-set(words_for(public(seed,r))))
    # Select independent restrictions using the visible null space.
    def choose(count):
        basis = []
        out = []
        for x in rng.sample(options,len(options)):
            d = axis(spec,x)
            if d not in span(basis):
                basis.append(d)
                out.append(x)
            if len(out)==count:
                return out
        raise ValueError("Incomplete public vocabulary")
    if width<0:
        return dict(kind="later",rows=[(0,0)]+[(x,0) for x in choose(r)]+[(0,x) for x in choose(r)])
    if width==0:
        return dict(kind="and",rows=[choose(2)])
    return dict(kind="linear",rows=[(x,rng.choice(options)) for x in choose(width)])


def outputs(spec,task):
    col = []
    k = spec["kernel"]
    for b in k:
        for a in k:
            x,y = spec["x"]^a,spec["y"]^b
            if task["kind"]=="and":
                p,q = task["rows"][0]
                value = character(x,p)&character(x,q)
            else:
                value = sum((character(x,p)^character(y,q))<<i
                            for i,(p,q) in enumerate(task["rows"]))
            col.append(value)
    return col


def analyze(col):
    # Test every value, not just the coordinate vectors.
    rank = len(col).bit_length()-1
    deriv = [col[d]^col[0] for d in natural(rank)]
    for j,y in enumerate(col):
        expected = col[0]
        for i in states(j):
            expected ^= deriv[i]
        if expected!=y:
            return None,dict(index=j,expected=expected,actual=y)
    return deriv,None


def direct(r,ts):
    # Row reduction on restrictions to the first coordinate.
    rows = {}
    for t in ts:
        v = t%2**r
        while v:
            p = v.bit_length()-1
            if p not in rows:
                rows[p] = v
                break
            v ^= rows[p]
    basis = []
    for i in range(r):
        if i not in rows:
            k = 1<<i
            for p,row in sorted(rows.items()):
                k |= character(k,row)<<p
            basis.append(k)
    return basis+[1<<p for p in sorted(rows)]


def choices(program,seed,r,col,width):
    deriv,miss = analyze(col)
    standard = natural(r)
    rng = Random(seed+1461*width)
    random = []
    for k in rng.sample(range(1,1<<r),(1<<r)-1):
        if k not in span(random):
            random.append(k)
    options = dict(original=standard,random=random)
    forecasts = {}
    work = {}
    if miss is None:
        ts = [sum((u>>j&1)<<i for i,u in enumerate(deriv)) for j in range(width)]
        for arm,reorder in [("active",False),("permutation",True)]:
            options[arm],work[arm] = coordinates(program,r,ts,reorder)
        options["direct"] = direct(r,ts)
        forecasts = {k:prediction(program,r,pullback(r,ts,b)) for k,b in options.items()}
    else:
        options.update(active=standard,permutation=standard,direct=standard)
    return dict(options=options,predicted=forecasts,work=work,witness=miss)


def signed(labels,width,basis):
    mapping = span(basis)
    s = len(mapping)
    check(sorted(mapping)==list(range(s)),"Noninvertible basis")
    result = []
    for j in mapping:
        for i in mapping:
            tag = labels[i+s*j]
            result += [tag,tag^((1<<width)-1)]
    return result


def stop(tree,codes,mode):
    pending = [0]
    leaves = []
    paid = 0
    while pending:
        i = pending.pop()
        node = tree["nodes"][i]
        f = int(node["family"],16)
        first = (f&-f).bit_length()-1
        y = codes[first]
        if mode=="unique":
            yes = f.bit_count()==1
        elif mode=="all":
            yes = all(codes[j]==y for j in states(f))
        elif mode=="first":
            yes = all((codes[j]^y)%2==0 for j in states(f))
        elif mode=="wiring":
            yes = all((first^j)%2==0 for j in states(f))
        else:
            raise ValueError("Unknown stopping program")
        if yes:
            check(all(codes[j]==y for j in states(f)),"Unsupported decision")
            leaves.append((i,y))
        else:
            paid += f.bit_count()
            pending.extend(k for k in node["next"] if k is not None)
    return dict(paid=paid,leaves=leaves)


def make_first(seed,spec,tree,program,width):
    r = spec["rank"]
    task = request(seed,spec,width)
    col = outputs(spec,task)
    data = choices(program,seed,r,col,len(task["rows"]))
    basis = data["options"]["active"]
    codes = signed(col,len(task["rows"]),basis)
    first = stop(tree,codes,STOPS[program[0]])
    return dict(task=task,first=first,**data)


def resume(tree,leaves,later):
    # Only pointers and the sealed tree are required for recall.
    pending = [i for i,y in leaves]
    released = []
    extra = 0
    while pending:
        i = pending.pop()
        node = tree["nodes"][i]
        count = int(node["family"],16).bit_count()
        if count==1:
            j = int(node["family"],16).bit_length()-1
            released.append((i,later[j]))
        else:
            extra += count
            pending.extend(k for k in node["next"] if k is not None)
    return dict(paid=extra,answers=released)
