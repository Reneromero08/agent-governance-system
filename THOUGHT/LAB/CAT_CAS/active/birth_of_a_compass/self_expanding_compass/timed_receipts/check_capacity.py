"""Check every predicted omission witness and measure all scheduled bits in the same service.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter
"""
from random import Random
import json


from required_bits import KIND,REVISION,ROOT,check,cli,digest,ident,open_record,save
from check_time import TreeMeter,boolean,observe,pack,proposals,model,queue,stream,time_trace
from choose_time import release
from edit_memory import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

PROOF = "b60cc7bb1078a53d600c8cd94ab4d0903f042e4d7d33459a1b5a08e9b2cf5628"


def certificate():
    src = (ROOT/"Timing.lean").read_text()
    locked,key = extract_locked_skeleton(src)
    check(digest(src.encode())==PROOF and locked.count("PROOF_SLOT:")==2 and
          verify_repair_preserves_lock(locked,src)[0],"Statement changed")
    vote = certify_lean_source(src,original_locked_source=locked)
    reports = [f"'Timing.{name}' depends on axioms: [propext]" for name in ("oneSpecial","purchases")]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.lock_sha256==key and
          vote.certificate_sha256==PROOF and vote.compiler_output.splitlines()==reports,
          "Lock failure "+vote.compiler_output[:240])
    return dict(proof=PROOF,lock=key,axioms=reports,status=vote.status)


def signatures(n,observed,omitted):
    cells = {}
    for s in range(n):
        key = tuple(x[:,s].tobytes() for m,x in observed.items() if m!=omitted)
        cells.setdefault(key,[]).append(s)
    return list(cells.values())


def contest(meter,observed,choice,means,truth,seed):
    histories = [[] for _ in range(meter.n)]
    rng = Random(seed)
    log = []
    # Every allowed job has one synchronous receipt. Several bits
    # of this same execution may now be requested.
    for m,x in observed.items():
        enabled = sorted((d,j) for task,d,j in choice if task==m)
        for d,j in enabled:
            for s in range(meter.n):
                z,receipt = observe(int(x[d,s])>>j&1,rng.getrandbits(64))
                histories[s].append(z)
                log.append([m,d,j,z,receipt])
    check(len(log)==meter.n*len(choice) and len(set(map(tuple,choice)))==len(choice),
          "Different measurement count")
    cells = {}
    for s,h in enumerate(histories):
        cells.setdefault(tuple(h),[]).append(s)
    groups = list(cells.values())
    issued = []
    released = complete = 0
    for live in groups:
        check(all(set(meter.class_for[u])<=set(live) for u in live),"Dropped worlds")
        if live==meter.class_for[live[0]]:
            complete += len(live)
        for m,values in truth.items():
            decision = release(means[m],live)
            floor = min(values)
            if decision is None:
                check(not any(all(values[s^k]==floor for s in live) for k in range(meter.n)),
                      "Missing valid action")
            else:
                k,price = decision
                check(price==floor and all(values[s^k]==floor for s in live),"Wrong price")
                issued.append([live[0],m,k,price])
                released += len(live)
    return dict(bits=len(choice),families=len(groups),complete=complete,released=released,
                actions=ident(issued),receipts=ident(log)),sorted(hex(sum(1<<s for s in g)) for g in groups)


def test(source,row,original):
    r = row["rank"]
    check(source["rank"]==r==original["rank"],"Different experiment")
    predicted = proposals(model(r),source)
    meter = TreeMeter(r)
    nodes = stream(meter.tree)
    observed,truth = {},{}
    for m,q in enumerate(queue(r)):
        f = boolean(r,q)
        costs = meter.read(f)
        check(costs==predicted[m],"Unsupported prediction")
        if m in source["allowed"]:
            check(max(costs)==min(costs),"Unsafe job")
            observed[m] = time_trace(meter,nodes,f)
        else:
            truth[m] = costs
    same = lambda cell:len({tuple(meter.class_for[s]) for s in cell})
    evidence = []
    if row["unresolved"]:
        for m in observed:
            groups = signatures(meter.n,observed,m)
            L = max(map(same,groups))
            if L>1:
                claim = next(v for v in row["evidence"] if v["job"]==m)
                check(L==claim["distinct"]==same(claim["sample"]) and
                      claim["slots"]==(L-1).bit_length() and
                      any(set(claim["sample"])<=set(g) for g in groups),"Unsupported witness")
                evidence.append([m,L,len(groups),2*len(groups)])
    check(len(evidence)==len(row["evidence"]),"Extra witness")
    baseline = source["policies"]["selected"]
    check(baseline==row["policies"]["original"],"Initial schedule changed")
    arms = {}
    for name,choice in row["policies"].items():
        check(choice[:len(baseline)]==baseline and len(choice)<=row["bound"],"Budget overrun")
        metrics,cells = contest(meter,observed,choice,predicted,truth,f"receipt/{r}/{name}")
        check(cells==row["families"][name],"Unpredicted difference")
        arms[name] = metrics
    check(arms["original"]["released"]==original["arms"]["selected"]["answers"]
          and arms["repaired"]["bits"]==arms["elsewhere"]["bits"],"Invalid comparison")
    work = sum(int(x[:,0].sum()) for x in observed.values())
    check(work==original["total_work"],"Additional purchases")
    print("Capacity",r,evidence,{k:(v["bits"],v["families"],v["released"]) for k,v in arms.items()},
          flush=True)
    return dict(rank=r,arms=arms,bound=evidence,work=work,available=meter.n*len(truth))


def verify(write,pin,score_pin):
    data = open_record((ROOT/"revised.holo").read_bytes(),pin,REVISION)
    plan = open_record((ROOT/"schedules.holo").read_bytes(),data["schedule"],KIND)
    scoring = (ROOT/"scores.json").read_bytes()
    check(digest(scoring)==score_pin and all(digest((ROOT/k).read_bytes())==v
          for k,v in data["source"].items()),"Changed follow-up")
    result = json.loads(scoring)
    check(result["schedules"]==data["schedule"] and all(digest((ROOT/k).read_bytes())==v
          for k,v in result["sources"].items()),"Changed meter")
    proof = certificate()
    results = [test(source,row,old) for source,row,old in zip(
               plan["blocks"],data["blocks"],result["results"],strict=True)]
    save("capacity.json",pack(dict(revision=pin,scores=score_pin,proof=proof,results=results,
                                    source=digest((ROOT/"check_capacity.py").read_bytes())))+b"\n",write)


if __name__=="__main__":
    verify(*cli(2))
