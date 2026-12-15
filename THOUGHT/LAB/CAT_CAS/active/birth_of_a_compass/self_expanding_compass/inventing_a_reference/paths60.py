"""Post-grade separation certificates built at the first contrary sign.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from collections import Counter,deque
from itertools import combinations
import sys
from source60 import HERE,require,pin,fetch,seal,inspect
from writer60 import load
from run60 import restore
from audit60 import END,TARGET,STRESS
from scalar58 import oracle


def bridge(a,b,s,positive,ticks=None):
    # Every joint continuation must identify the two residues
    # at each purchased date. Search from either copy of the
    # contrary sign to any earlier class with a normal sign.
    start = (s%a,a+s%b)
    prev = dict.fromkeys(start)
    todo = deque(start)
    while todo:
        v = todo.popleft()
        h,r = (a,v) if v<a else (b,v-a)
        for t in range(s+1+(r-s-1)%h,END,h):
            if ticks is not None and t not in ticks:
                continue
            u = a+t%b if v<a else t%a
            if u in prev:
                continue
            prev[u] = (v,t)
            if u in positive:
                path = []
                while prev[u]:
                    u,date = prev[u]
                    path.append(date)
                return tuple(sorted(path)),None
            todo.append(u)
    return (),set(prev)


def check(a,b,s,plus,path,component):
    # Independent check by equality closure on the proposed dates.
    if path:
        require(s<path[0]<=path[-1]<END and len(path)==len(set(path)),"time")
        left,right = {s%a},{s%b}
        for _ in path:
            for t in path:
                if t%a in left or t%b in right:
                    left.add(t%a)
                    right.add(t%b)
        require(any(t%a in left or t%b in right for t in plus),"no separation")
        return
    # Explicit joint completion, negative on the component of the
    # surprise and positive elsewhere. No pre-guard question can
    # force an answer between these two widths on every completion.
    require(s%a in component and a+s%b in component and
            all(t%a not in component and a+t%b not in component for t in plus),"prefix")
    require(all((t%a in component)==(a+t%b in component) for t in range(s+1,END)),"suffix")


def design(d,s,plus):
    # No surviving-period list, later purchases, grades or latent phase.
    normals = {h:{t%h for t in plus} for h in range(2*d,640,d)}
    widths = [h for h in normals if s%h not in normals[h]]
    plan = []
    for a,b in combinations(widths,2):
        positive = normals[a] | {a+r for r in normals[b]}
        path,component = bridge(a,b,s,positive)
        check(a,b,s,plus,path,component)
        plan.append((a,b,path))
    return widths,plan


def run(mode):
    *_,rules,level,feature,learner,params,reader = load()
    bags,tags = restore()
    require(fetch("results60")[0]["sources"]==tags,"shards")
    twins,sha = fetch("twins60")
    targets = {(r[0],r[1]) for r in twins["cases"]}
    scopes = {key:Counter() for key in ("all","stress","twins")}
    rows = []
    for i,bag in enumerate(bags):
        for name,entry in bag.items():
            note = entry["notes"]["active"]
            ref = note.get("reference")
            if not ref or ref["surprise"] is None or ref["surprise"]>=END:
                continue
            s = ref["surprise"]
            signs = inspect(entry,feature,learner,rules,params)
            d,p = ref["base"]
            _,base = oracle([(t,x) for t,x in signs if t<ref["from_tick"]],d,p,range(s+1))
            plus = [t for t,x in signs if t<s]
            require(all((x==base[t])==(t<s) for t,x in signs if t<=s)
                    and dict(signs)[s]==-base[s],"first surprise")
            widths,plan = design(d,s,plus)
            dates = sorted({t for a,b,path in plan for t in path})
            budget = 607-sum(t<=s for t,*_ in note["witness"])
            require(budget>=0 and budget>=ref["follow"],"budget")
            # Only now compare the design to the actual suffix.
            actual = {t for t,x in signs if s<t<END}
            paid = {t for t,*_ in note["witness"] if s<t<END}
            count = Counter(cases=1,widths=len(widths),pairs=len(plan),dates=len(dates),
                            budget=budget,used=len(paid),fits=int(len(dates)<=budget),
                            single=int(len(widths)==1),empty=int(not widths))
            for a,b,path in plan:
                count["length_"+str(len(path))] += 1
                if path:
                    positive = {t%a for t in plus}|{a+t%b for t in plus}
                    for key,ticks in (("paid",paid),("measured",actual)):
                        ok,_ = bridge(a,b,s,positive,ticks)
                        count[key+"_certified"] += int(bool(ok))
                else:
                    count["nested"] += int(b%a==0)
            count["full"] += int(bool(plan) and not count["length_0"])
            count["full_in_budget"] += int(bool(count["full"]) and len(dates)<=budget)
            count["indirect"] += int(any(len(path)>1 for a,b,path in plan))
            for key in ["all"]+(["stress"] if name in STRESS else [])+(["twins"] if (i,name) in targets else []):
                scopes[key].update(count)
            rows.append([i,name,s,widths,budget,plan,dates,dict(count)])
    print("prefix plans",{k:dict(c) for k,c in scopes.items()},flush=True)
    seal("paths60",dict(reader=reader,shards=tags,twins=sha,code=pin(HERE/"paths60.py"),
         totals=scopes,rows=rows),mode)


if __name__=="__main__":
    run(sys.argv[1])
