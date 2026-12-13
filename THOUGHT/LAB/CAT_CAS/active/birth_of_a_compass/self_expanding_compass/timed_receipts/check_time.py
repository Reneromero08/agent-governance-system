"""Measure synchronous decisions from individual live families and certify deferred placements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter
"""
from functools import lru_cache
from random import Random

import numpy as np

from choose_time import (KIND,PARENT,ROOT,check,cli,digest,ident,model,open_record,pack,prior,
                         queue,release,reopen,save)
from audit_extension import TreeMeter,boolean
from score_probes import observe


def stream(tree):
    return [(int(node["family"],16),[child for child in node.get("next",[]) if child is not None])
            for node in tree["nodes"]]


def time_trace(meter,nodes,f):
    # Reconstruct the live decision to continue, separately for
    # every actual origin. No assumed pair law in this traversal.
    n = meter.n
    h = np.arange(2*n)%2
    world = np.arange(2*n)//2
    y = np.array([f>>i&1 for i in range(n)],dtype=np.uint8)
    record = np.zeros((meter.tree["maximum"],n),dtype=np.int64)
    for s in range(n):
        labels = int.from_bytes(np.packbits(h^y[world^s],bitorder="little"),"little")
        pending = [(0,0)]
        served = 0
        while pending:
            index,depth = pending.pop()
            live,children = nodes[index]
            if live&labels in (0,live):
                served += live.bit_count()
            else:
                check(children,"No continuation")
                record[depth,s] += live.bit_count()
                pending.extend((j,depth+1) for j in children)
        check(served==2*n,"Incomplete service")
    check(record.sum(axis=0).tolist()==meter.read(f),"Timing total mismatch")
    return record


def classes(n,tables):
    # Independent full-record upper bound. No restrictions on
    # which time or bit is observed here.
    result = {}
    for s in range(n):
        key = tuple(t[:,s].tobytes() for t in tables)
        result.setdefault(key,[]).append(s)
    return list(result.values())


def constraints(n,trace):
    all_cells = classes(n,list(trace.values()))
    essential = []
    for m in trace:
        cells = classes(n,[v for k,v in trace.items() if k!=m])
        if len(cells)<len(all_cells):
            essential.append([m,len(cells),max(cells,key=len)])
    return dict(full=len(all_cells),minimum=min(map(len,all_cells)),
                maximum=max(map(len,all_cells)),essential=essential)


def proposals(agent,block):
    jobs = queue(agent.r)
    check(ident(jobs)==block["catalogue"],"Changed jobs")
    weight = prior()[1][1]
    base = block["per_job"][0]-weight*agent.effect(jobs[0])[0].bit_count()
    expected = [[base+weight*x.bit_count() for x in agent.effect(q)] for q in jobs]
    check(ident(expected)==block["costs"],"Different price model")
    return expected


def replay(meter,block,time,mode):
    sequence = block["policies"][mode]
    check(len(set(m for m,_,_ in sequence))==len(sequence),"Repeated job")
    groups = [list(range(meter.n))]
    history = []
    log = []
    rng = Random(f"depth/{meter.r}/{mode}")
    for m,d,k in sequence:
        check(m in time and 0<=d<block["depth"] and 0<=k<(2*meter.n).bit_length(),"Bad reading")
        next_groups = []
        for group in groups:
            zero,one = [],[]
            for s in group:
                bit,loan = observe(int(time[m][d,s])>>k&1,rng.getrandbits(64))
                (zero,one)[bit].append(s)
                log.append([m,bit,loan])
            next_groups.extend(cell for cell in (zero,one) if cell)
        groups = next_groups
        history.append([len(groups),max(map(len,groups))])
    check(sorted(hex(sum(1<<s for s in cell)) for cell in groups)==block["families"][mode],
          "Different live sets")
    check(all(set(meter.class_for[s])<=set(cell) for cell in groups for s in cell),
          "Top x distinction in this grammar")
    return groups,history,ident(log)


def evaluate(block):
    r = block["rank"]
    agent = model(r)
    proposed = proposals(agent,block)
    meter = TreeMeter(r)
    check(ident(meter.tree["nodes"])==block["tree"],"Different search")
    n = meter.n
    nodes = stream(meter.tree)
    costs = []
    time = {}
    for m,q in enumerate(queue(r)):
        f = boolean(r,q)
        prices = meter.read(f)
        costs.append(prices)
        if len(set(prices))==1:
            time[m] = time_trace(meter,nodes,f)
    check(costs==proposed and list(time)==block["allowed"],"Wrong admissibility")
    hashes = sorted((m,ident(arr.tolist())) for m,arr in time.items())
    check(ident(hashes)==block["clocks"],"Wrong schedule")
    linear = []
    for i in range(2*r):
        trace = time_trace(meter,nodes,boolean(r,[(0,i,i)]))
        check(not np.ptp(trace,axis=1).any(),"Linear timing contrast")
        linear.append(ident(trace.tolist()))
    lower = constraints(n,time)
    print("Trace",r,len(time),lower,flush=True)
    deferred = [m for m in range(len(costs)) if m not in time]
    index = np.arange(n)
    best = {m:min(costs[m]) for m in deferred}
    minima = {m:np.array(costs[m])[index[:,None]^index[None,:]]==best[m] for m in deferred}

    @lru_cache(None)
    def audit(live):
        issued = []
        for m in deferred:
            decision = release(proposed[m],live)
            valid = minima[m][list(live)].all(axis=0)
            if decision is None:
                check(not valid.any(),"Unnecessary abstention")
            else:
                k,price = decision
                check(price==best[m] and valid[k],"Unsafe approval")
                issued.append([m,k,price])
        return len(issued),ident(issued)

    arms = {}
    for name in block["policies"]:
        cells,history,receipt = replay(meter,block,time,name)
        decisions = [audit(tuple(cell)) for cell in cells]
        served = sum(len(cell)*a[0] for cell,a in zip(cells,decisions,strict=True))
        resolved = sum(len(cell) for cell in cells if cell==meter.class_for[cell[0]])
        arms[name] = dict(steps=history,groups=len(cells),resolved=resolved,
                          answers=served,receipts=receipt,actions=ident(decisions))
    witness = None
    if block["policies"]["selected"]:
        m,d,k = block["policies"]["selected"][0]
        b = next(s for s in range(n) if int(time[m][d,0]^time[m][d,s])>>k&1)
        witness = dict(job=m,expression=queue(r)[m],depth=d,bit=k,total=costs[m][0],
                       origins=[0,b],at_depth=[int(time[m][d,s]) for s in (0,b)])
    print("Strict",r,len(deferred)*n,arms["selected"]["answers"],arms["selected"]["steps"],flush=True)
    return dict(rank=r,n=n,classes=n//len(meter.class_for[0]),bit_floor=2*r-1,trace=lower,
                total_work=sum(costs[m][0] for m in time),deferred=len(deferred),controls=linear,
                witness=witness,arms=arms)


def score(write,pin):
    reopen(PARENT)
    data = open_record((ROOT/"schedules.holo").read_bytes(),pin,KIND)
    check(data["parent"]==PARENT and all(digest((ROOT/k).read_bytes())==v
          for k,v in data["source"].items()),"Unsealed input")
    check([b["rank"] for b in data["blocks"]]==[3,4],"Lost size")
    scores = [evaluate(b) for b in data["blocks"]]
    sources = {k:digest((ROOT/k).read_bytes()) for k in (
        "check_time.py","../extending_the_probe/audit_extension.py",
        "../discovering_a_cost_probe/price_oracle.py","../discovering_a_cost_probe/score_probes.py")}
    save("scores.json",pack(dict(schedules=pin,sources=sources,results=scores))+b"\n",write)


if __name__=="__main__":
    score(*cli(1))
