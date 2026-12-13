"""Run one archived plan per choice and verify the choices, witness, and deployments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer when to commit or defer a second question from a joint obstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed public software catalogues and active programs in restored phase memory
"""
from itertools import combinations
from collections import Counter
import sys
import numpy as np

from routing import (PLACE,ROOT,TREES,Builder,WORDS,check,cli,complete,decode,
                     digest,dispatch,ident,load,menu,pair,previous,restart,
                     sample,save,seal)
from growth import ancestor,restore
from new_worlds import draw,generate
from plan_inquiry import measures
from inquiry_trial import exact
from meter_inquiry import solve
from audit_inquiry import bill,dictionary,feasible,replay
from check_share import history
from verify_growth import rebuild

ARMS = ("route","wait","commit","direct","reset","exact")


def stream():
    for level,start in enumerate((752020000,752030000)):
        for i in range(64):
            for w in pair(start+i,*((6,7) if level else (2,0))):
                yield level,i,"test",w
    for kind in range(1,5):
        for j,w in enumerate(generate(kind,55000,32)):
            yield 1+kind,j,"diagnostic",w
    for k,name in enumerate(("impossible","silent","familiar")):
        for j in range(16):
            yield 6+k,j,name,draw(3,752040000+k*1000+j,name)


def choose(device,guard,reset,patterns):
    builder = Builder(device,patterns)
    chosen,cost = dispatch(builder,guard)
    alternate,_ = dispatch(builder,reset)
    options = builder.options(builder.live,device.budget,2)
    _,b,c = measures(device.roles,builder.live)
    direct = int(any(len(a)==2 and v[1]-v[2]==b-c for a,v,p in options))
    return dict(route=chosen,wait=0,commit=1,direct=direct,reset=alternate),cost


def plans(write,pin):
    reader,guard = restart(pin)
    _,archive,patterns = previous()
    rows = []
    for k,i,kind,w in stream():
        d = menu(w)
        choices,work = choose(d,guard,reader["baseline"],patterns)
        # Each arm receives its own single build. Do not retry a failed release.
        result = {arm:Builder(d,patterns).build(archive[ix]) for arm,ix in choices.items()}
        result["exact"] = exact(d,patterns)
        rows.append(dict(level=k,unit=i,kind=kind,world=ident(vars(w)),choices=choices,
                         inspection=work,results=result))
    check(len(rows)==432 and len({r["world"] for r in rows})==432,"Missing or repeated test")
    save("trees.holo",seal(TREES,dict(parent=pin,rows=rows)),write)


def deploy(write,pin):
    obj = load("trees.holo",TREES,pin)
    restart(obj["parent"])
    receipt = [solve(w,row,pin) for (_,_,_,w),row in zip(stream(),obj["rows"],strict=True)]
    save("cold.json",dict(parent=pin,deployments=receipt),write)


def profiles(roles,opts):
    # Recount every pair of physical states. No reference to fitted methods.
    rows = []
    for n in (1,2):
        for action in combinations(range(len(opts)),n):
            p = sum(opts[k][2] for k in action)
            if p>2:
                continue
            observations = list(zip(*(opts[k][3] for k in action),strict=True))
            if len(set(observations))<2:
                continue
            a = b = c = 0
            for i,j in combinations(range(len(roles)),2):
                if observations[i]!=observations[j]:
                    a += 1
                    b += int(roles[i][0]==roles[j][0])
                    c += int(roles[i]==roles[j])
            rows.append((n,a,b,c,p))
    return rows


def independent_choice(rule,evidence):
    if not evidence:
        return 0
    ix,k,rev = rule
    x,y,z,e = WORDS[ix]
    def score(width):
        return max(((x*a+y*b+z*c)/(p**e) for n,a,b,c,p in evidence if n==width),default=0)
    return int((score(2)>score(1)*k/16)!=rev)


def verify_case(w,row,use,guard,reset,archive,pin):
    kind = row["kind"]
    available = dictionary(w,kind=="familiar")
    possible = feasible(w.roles,available,list(range(len(w.roles))),2)
    check(possible==(kind!="impossible"),"Bad calibration")
    construct = rebuild(w.roles,available)
    evidence = profiles(w.roles,available)
    check(len(evidence)==row["inspection"],"Cost mismatch")
    initial = [v for v in evidence if v[0]==1]
    expected = dict(route=independent_choice(guard,evidence),wait=0,commit=1,
                    reset=independent_choice(reset,evidence))
    conflicts = sum(g==h and y!=z for (g,y),(h,z) in combinations(w.roles,2))
    expected["direct"] = int(any(n==2 and b-c==conflicts for n,a,b,c,p in evidence))
    check(expected==row["choices"],"Bad dispatch")
    check(set(row["results"])==set(ARMS)==set(use),"Missing result")
    accepted = {}
    for arm in ARMS:
        log = row["results"][arm]
        if arm!="exact":
            check(construct(archive[expected[arm]])==log["tree"],"Post-selection change")
        cost = replay(w,available,log,use[arm],pin+row["world"],False)
        accepted[arm] = int(cost<=2)
        if arm=="exact" or kind not in ("test","diagnostic"):
            check(accepted[arm]==possible,"Control error")
        if kind=="silent":
            check(cost==0,"Charged silent query")
    return initial,accepted


def aggregate(samples,k):
    counts = {arm:sum(s[3][arm] for s in samples) for arm in ARMS}
    union = sum(max(s[3]["wait"],s[3]["commit"]) for s in samples)
    costs = {arm:bill([s[0] for s in samples],[s[1] for s in samples],arm) for arm in ARMS}
    result = dict(counts=counts,union=union,bills=costs,inspection=sum(s[0]["inspection"] for s in samples))
    if k<2:
        check(len(samples)==128,"Missing tests")
        paired = [(samples[j],samples[j+1]) for j in range(0,128,2)]
        ceiling = 0
        for a,b in paired:
            check(a[0]["unit"]==b[0]["unit"] and a[2]==b[2],"Unmatched marginal scores")
            ceiling += max(a[3][p]+b[3][p] for p in ("wait","commit"))
        differences = {}
        for ref in ("wait","commit"):
            delta = [sum(s[3]["route"]-s[3][ref] for s in ab)/2 for ab in paired]
            boot = np.random.default_rng(883000+k).choice(delta,(10000,64)).mean(axis=1)
            diffs = [s[3]["route"]-s[3][ref] for s in samples]
            differences[ref] = dict(mean=sum(delta)/64,ci=np.quantile(boot,[.025,.975]).tolist(),
                                    wins=diffs.count(1),losses=diffs.count(-1))
        result.update(marginal_ceiling=ceiling,comparisons=differences,
                      passed=all(r["mean"]>=.25 and r["ci"][0]>0 for r in differences.values()))
    print(k,counts,"union",union,"inspection",result["inspection"],flush=True)
    return result


def check_obstruction(record):
    menus = sample(752000000,12)
    syntax = list(complete())
    check(len(syntax)==23544 and ident(syntax)==record["syntax"],"Bad grammar")
    sizes = []
    joint = (1<<23544)-1
    for d,raw in zip(menus,record["successes"]):
        independent = rebuild(d.roles,d.questions)
        def complete_tree(node):
            if node[0]!="query":
                return node[0]=="output"
            return all(complete_tree(child) for x,child in node[2])
        got = sum(1<<k for k,program in enumerate(syntax) if complete_tree(independent(program)))
        check(hex(got)==raw,"Wrong version space")
        joint &= got
        sizes.append(joint.bit_count())
    check(sizes==record["steps"] and not joint,"No conflict")
    def intersection(indices):
        out = (1<<23544)-1
        for j in indices:
            out &= int(record["successes"][j],16)
        return out
    selected = set(record["minimal"])
    check(len(selected)>1 and not intersection(selected) and
          all(intersection(selected-{i}) for i in selected),"Invalid minimal witness")


def audit(write,pin,cold):
    obj = load("trees.holo",TREES,pin)
    raw = (PLACE/"cold.json").read_bytes()
    check(digest(raw)==cold and decode(raw)["parent"]==pin,"Lost receipts")
    record,guard = restart(obj["parent"])
    parent,archive,patterns = previous()
    check(restore(record["weights"],parent["events"])==archive and
          restore(parent["weights"],parent["events"])==archive,"Rollback failed")
    check_obstruction(record["proof"])
    cases = {k:[] for k in range(9)}
    for (k,i,kind,w),row,use in zip(stream(),obj["rows"],decode(raw)["deployments"],strict=True):
        check((k,i,kind,ident(vars(w)))==(row["level"],row["unit"],row["kind"],row["world"]),
              "Device drift")
        before,ok = verify_case(w,row,use,guard,record["baseline"],archive,pin)
        cases[k].append((row,use,before,ok))
    stats = [aggregate(cases[k],k) for k in range(9)]
    old = history(dict(ancestor()[0],weights=record["weights"]))
    save("scores.json",dict(guard=guard,rule=WORDS[guard[0]],levels=stats,retention=old,
           child=obj["parent"],trees=pin,cold=cold,passed=all(x["passed"] for x in stats[:2])),write)


if __name__=="__main__":
    phase = sys.argv.pop(1)
    f,n = {"plans":(plans,1),"deploy":(deploy,1),"audit":(audit,2)}[phase]
    f(*cli(n))
