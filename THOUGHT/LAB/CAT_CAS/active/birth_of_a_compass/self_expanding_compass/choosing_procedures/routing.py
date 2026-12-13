"""Find incompatible policy families and learn one conditional call in phase memory.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer when to commit or defer a second question from a joint obstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed public software catalogues and active programs in restored phase memory
"""
from fractions import Fraction
from random import Random
from functools import lru_cache

from matched import PLACE,pair
from growth import (ROOT,check,cli,decode,digest,fit,ident,open_record,pack,
                    priority,resume,restore,wrap)
from collision import complete
from grow_planner import Builder,menu,WORDS
from plan_inquiry import value
from formalgen import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

ANCHOR = "2b82206714284d9a773d96e9a6492da1e378fac75476cafac18e9476ec049c89"
PROOF = "40407adecc48d2c3bf17b3fbcc1fe3dc0389e9396071ea227e3b13f1bafe6190"
KIND = "compass.route.v1"
TREES = "compass.route_plans.v1"
FILES = ("PROTOCOL.md","Route.lean","matched.py","routing.py","use_route.py","test_route.py",
         "../growing_rules/collision.py","../growing_rules/one_update.py")


@lru_cache(None)
def previous():
    return resume(ANCHOR,1)


@lru_cache(None)
def certificate():
    source = (PLACE/"Route.lean").read_text()
    skeleton,key = extract_locked_skeleton(source)
    check(digest(source.encode())==PROOF and skeleton.count("PROOF_SLOT:")==4 and
          verify_repair_preserves_lock(skeleton,source)[0],"Obligations differ")
    vote = certify_lean_source(source,original_locked_source=skeleton)
    expected = [f"'Route.{x}' does not depend on any axioms" for x in
                ("alias","joint","budget","restore")]
    check(vote.passed and vote.status=="lean_kernel_verified" and vote.certificate_sha256==PROOF
          and vote.lock_sha256==key and vote.compiler_output.splitlines()==expected,"Unverified")
    return dict(lock=key,source=PROOF,status=vote.status,axioms=expected)


def seal(kind,data):
    files = {k:digest((PLACE/k).read_bytes()) for k in FILES}
    return wrap(kind,dict(data=data,inputs=files,certificate=certificate()))


def load(name,kind,pin):
    raw = (PLACE/name).read_bytes()
    obj = open_record(raw,pin,kind)["data"]
    check(raw==seal(kind,obj),"Changed runtime")
    return obj


def save(name,data,write):
    raw = data if type(data) is bytes else pack(data)+b"\n"
    path = PLACE/name
    if write and not path.exists():
        with path.open("xb") as handle:
            handle.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,len(raw),digest(raw),flush=True)
    return digest(raw)


def sample(start,count):
    all_menus = [menu(w) for i in range(count) for w in pair(start+i)]
    Random(start+537000).shuffle(all_menus)
    return all_menus


def conflict(group):
    syntax = tuple(complete())
    check(len(syntax)==len(set(syntax))==23544,"Incomplete language")
    universe = (1<<len(syntax))-1
    masks,steps,remaining,work = [],[],universe,0
    for b in group:
        solved = 0
        for i,p in enumerate(syntax):
            attempt = b.build(p)
            work += attempt["scores"]
            if attempt["success"]:
                solved |= 1<<i
        masks.append(solved)
        remaining &= solved
        steps.append(remaining.bit_count())
        if not remaining:
            break
    if remaining:
        return None
    def common(indices):
        x = universe
        for i in indices:
            x &= masks[i]
        return x
    chosen = set(range(len(masks)))
    for j in range(len(masks)):
        if not common(chosen-{j}):
            chosen.discard(j)
    check(not common(chosen) and all(common(chosen-{j}) for j in chosen),"Redundant witness")
    return dict(syntax=ident(syntax),bits=len(syntax),steps=steps,scores=work,
                successes=[hex(m) for m in masks],minimal=sorted(chosen),
                witnesses=[vars(group[i].d) for i in sorted(chosen)])


def maxima(options,j):
    values = [[],[]]
    for action,features,price in options:
        values[len(action)-1].append(value(WORDS[j],features,price))
    return tuple(max(bucket,default=0) for bucket in values)


def decide(guard,values):
    j,k,reverse = guard
    a,b = values
    return int((16*b>k*a)^bool(reverse))


def performance(group,archive):
    return [tuple(b.build(p)["success"] for p in archive) for b in group]


def synthesize(group,archive,priorities):
    results = performance(group,archive)
    check(all(any(pair) for pair in results),"Archive cannot realize these choices")
    roots = [b.options(b.live,b.d.budget,2) for b in group]
    winner,best = None,None
    tried = 0
    for j in range(len(WORDS)):
        measurements = [maxima(o,j) for o in roots]
        for k in range(65):
            gap = min(Fraction(abs(16*b-k*a),max(1,abs(16*b)+abs(k*a))) for a,b in measurements)
            for reverse in (0,1):
                guard = (j,k,reverse)
                correct = sum(r[decide(guard,v)] for r,v in zip(results,measurements,strict=True))
                key = (correct,gap,priorities[j],-j,-k,-reverse)
                tried += 1
                if best is None or key>best:
                    best,winner = key,guard
    return winner,dict(tried=tried,solved=best[0],margin=str(best[1]),outcomes=results,
                       candidate_scores=sum(map(len,roots))*len(WORDS))


def dispatch(b,guard):
    options = b.options(b.live,b.d.budget,2)
    if not options:
        return 0,0
    return decide(guard,maxima(options,guard[0])),len(options)


def tag(guard):
    # A typed field in the second 15-bit slot. It is decoded as a
    # comparison, never executed as another measurement plan.
    j,k,rev = guard
    check(0<=j<108 and 0<=k<=64 and rev in (0,1),"Unencodable guard")
    return (rev+1,(j,k))


def recover(weights,receipt):
    obj,programs,patterns = previous()
    decoded = restore(weights,obj["events"]+[dict(output=receipt)])
    check(decoded[:-1]==programs,"Damaged parent")
    span,order = decoded[-1]
    guard = (*order,span-1)
    check(tag(guard)==decoded[-1],"Malformed route")
    return guard


def restart(pin):
    data = load("route.holo",KIND,pin)
    check(digest(data["parent"].encode())==ANCHOR and ident(data["weights"])==data["native"],
          "Wrong parent or state")
    active = recover(data["weights"],data["field"])
    check(ident(active)==data["prediction"]["guard"],"Lost selection")
    return data,active


def run(write):
    parent,archive,patterns = previous()
    dev = [Builder(d,patterns) for d in sample(752000000,12)]
    proof = conflict(dev)
    if not proof or len(proof["minimal"])<2 or not all(map(any,performance(dev,archive))):
        save("rejection.json",dict(reason="No joint trigger",diagnosis=proof),write)
        return
    print("Intersection",proof["steps"],"minimal",proof["minimal"],flush=True)
    guard,search = synthesize(dev,archive,priority(parent["weights"]))
    baseline,reset = synthesize(dev,archive,[0.]*108)
    prediction = dict(guard=ident(guard),claim="Retain the successes of both archived planners")
    validation = [Builder(d,patterns) for d in sample(752010000,16)]
    outcomes = performance(validation,archive)
    choices = [dispatch(b,guard)[0] for b in validation]
    won = sum(row[choice] for row,choice in zip(outcomes,choices,strict=True))
    fixed = list(map(sum,zip(*outcomes,strict=True)))
    data = dict(proof=proof,search=search,reset=reset,baseline=baseline,prediction=prediction,
                validation=dict(choices=choices,results=outcomes,correct=won,fixed=fixed))
    print("Guard",guard,WORDS[guard[0]],"reset",baseline,"validation",won,fixed,flush=True)
    if not (won>max(fixed) and won==sum(map(any,outcomes))):
        save("rejection.json",dict(reason="Validation veto",evidence=data),write)
        return
    field = tag(guard)
    weights,bill = fit(parent["weights"],[archive[-1],field])
    check(recover(weights,ident(field))==guard,"Readout veto")
    data.update(parent=(ROOT/"growth1.holo").read_text(),field=ident(field),
                weights=weights,native=ident(weights),fit=bill)
    pin = save("route.holo",seal(KIND,data),write)
    check(restart(pin)[1]==guard,"Failed cold restart")


if __name__=="__main__":
    run(*cli(0))
