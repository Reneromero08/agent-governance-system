"""The independent grade checks exact source identity and all reachable branches.

FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
from itertools import product
from frame51 import require,cw,previous,WINDOW,HORIZON,HISTORY
from run51 import unknowns,WIDTHS
from reference51 import two_probe_counts,binary_reference,malformed,INPUTS
from identify51 import identify,apply
from run50 import worlds,NOVEL,FIRST
from blind50 import historical,halves,pick,LONG
from grade50 import mark
from verify50 import scalar


def audit_routes(data):
    result = {}
    best,branches = two_probe_counts(cw.GROUP,cw.act)
    require(best==4,"two-query ambiguity")
    for key,arm in data.items():
        work = Counter()
        length = 4 if key=="old" else 3
        for row,truth in zip(arm["rows"],cw.GROUP,strict=True):
            found = tuple(row["proposed"])
            require(found==truth and row["calls"]==length,"route")
            require(all(apply(found,x)==cw.act(truth,x) for x in INPUTS),"action")
            work.update(row.get("work",{}))
        require(arm["trials"]==16*length*384 and arm["moves"]==10*arm["trials"]
                and arm["pre"]==arm["post"],"unrestored")
        result[key] = dict(correct=len(arm["rows"]),vectors=length*384,
                           trials=arm["trials"],moves=arm["moves"],work=work)
    print("routes",result,"two-query minima",best,branches,flush=True)
    return dict(arms=result,minimum=best,branches=branches)


def selectors(rows):
    counts = defaultdict(Counter)
    for (d,a,b),(size,truth) in zip(rows,unknowns(),strict=True):
        require(d==size and tuple(a["proposed"])==tuple(b["proposed"])==truth,"selector")
        require(a["calls"]<=b["calls"]==1+(d-1).bit_length(),"rounds")
        counts[str(d)].update(n=1,active=a["calls"],binary=b["calls"],
            active_work=sum(a["work"].values()),one_at_a_time=d+1,
            active_symbols=a["calls"]*(d+128),binary_symbols=b["calls"]*(d+128))
    require(set(counts)==set(map(str,WIDTHS)),"widths")
    print("selectors",len(rows),dict(counts[str(max(WIDTHS))]),flush=True)
    return counts


def outside():
    malformed(identify)
    malformed(binary_reference)
    stream = iter(((1,),(-1,),(-1,)))
    try:
        binary_reference(3,lambda _:next(stream))
    except ValueError:
        pass
    else:
        raise ValueError("unused code")
    def parity(x):
        a,b,c,_ = x
        return a,b,c,a*b*c
    def exception(x):
        return (*x[:3],-x[3]) if x==(-1,1,1,1) else x
    def constant(x):
        return *x[:3],1
    stats = {}
    for f in (parity,exception,constant):
        probes = []
        def send(x):
            probes.append(x)
            return f(x)
        m,_,_ = identify(4,send)
        require(all(apply(m,x)==f(x) for x in probes),"calibration")
        failed = [x for x in INPUTS if apply(m,x)!=f(x)]
        stats[f.__name__] = dict(proposed=m,probes=probes,wrong=len(failed),
                complement=INPUTS[-1] in failed,one_minus=sum(x in failed for x in cw.PROBES))
    require([r["wrong"] for r in stats.values()]==[8,1,8],"out-of-class")
    print("outside",stats,flush=True)
    return stats


def diagnose(history):
    archive,ref = previous("predict50")
    require(ref==HISTORY,"prior")
    code,rule,*_ = historical()
    totals = defaultdict(Counter)
    cases = []
    keys = {(i,key) for i,bag in enumerate(archive["archive"]) for key,entry in bag.items()
            if entry["notes"]["learned"]["promoted"]}
    for i,name,trace in history:
        keys.remove((i,name))
        info = archive["archive"][i][name]["notes"]["learned"]
        sides = dict(worlds(FIRST+10*i))[name]
        # Verify selected signs independently via the grader's tape after sealing.
        obs = [(t,2*sides[LONG-WINDOW+t]-1) for t,a,s,f,ask,v,k in info["witness"] if v or not ask]
        count = Counter(cases=1,steps=len(trace["steps"]),written=int(trace["written"]))
        for item,promoted in zip(trace["steps"],info["promoted"],strict=True):
            t,d,p,k,m = promoted
            slots = scalar(obs[:m],d,p)
            active = {i%d for i in range(WINDOW,WINDOW+HORIZON)}
            critical = active-slots.keys()
            law = [(j%d+1)*p**(j//d%2) for j in range(WINDOW,WINDOW+HORIZON)]
            require(item["model"]==law and item["holes"]==d-len(slots)
                    and item["need"]==len(critical) and item["rival"]==min(critical,default=None),
                    "critical set")
            live = scalar(obs,d,p)
            if live is None:
                require(item["left"] is None,"false live clock")
            else:
                require(item["left"]==d-len(live) and item["critical"]==len(active-live.keys()),
                        "final ambiguity")
            count.update(holes=item["holes"],critical=item["need"],
                avoidable=item["holes"]-item["need"],wide=int(d>HORIZON),
                steps_reduced=int(item["holes"]>item["need"]),synthetic=item["work"]["synthetic"],
                work=sum(item["work"].values())-item["work"]["synthetic"])
        count.update(fold_conflicts=item["revealing"],refused_live=int(
                     not trace["written"] and live is not None))
        forecast = trace["alternative"]
        if forecast:
            require(trace["audited"] and not trace["written"] and item["critical"]==0,"early release")
            require(forecast==[live[j%d]*p**(j//d%2) for j in range(WINDOW,WINDOW+128)],"release")
            truth = sides[LONG:]
            jobs,book = pick(halves(FIRST+10*i+2,HORIZON,code,rule),truth)
            # An encoding of the requested horizon only. The terminal sign is unused.
            r = mark([1,[1,*forecast]],truth,jobs,book,code,rule)
            count.update(extra=1,wrong=1-r["exact"],verified=r["verified"])
            cases.append([i,name,d,item["left"],r])
        for k in [name,"all"]+(["novel"] if name in NOVEL else []):
            totals[k].update(count)
    require(not keys,"omitted promotions")
    for key in ("all","novel","outside"):
        print(key,dict(totals[key]),flush=True)
    return dict(totals=totals,cases=cases)


def evaluate(data):
    return dict(routes=audit_routes(data["routes"]),selectors=selectors(data["trials"]),
                outside=outside(),history=diagnose(data["history"]))
