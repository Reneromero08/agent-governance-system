"""Grade the original and shared purchases against their own replies and all seven-site masks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh disclose222.py shared --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from unittest.mock import patch

from band222 import prior, options, require, route
from sealed222 import ARMS, DECISIONS, REPLIES
from shared222 import select, expand

TABLE = ("evaluation","judgment","results","midpoint_matches","direct","waves","requests","radius","shared")
SRC = ("disclose222.py","shared222.py","sealed222.py","radius222.py","stress_score220.py","questions218.py",
       "evaluate218.py","decide220.py","deliver220.py","radius220.py","cross220.py","cross218.py")


def outcomes(rows,a):
    return [r["out"][a]["credit"] for r in rows]


def report(rows,costs):
    eligible = [r for r in rows if r["eligible"] and r["valid"]]
    result = {}
    for a in ARMS:
        def complete(subset):
            return [i for i in sorted({t["packet"] for t in subset})
                    if all(outcomes([t for t in subset if t["packet"]==i],a))]
        failed = []
        for r in rows:
            t = r["out"][a]
            if not t["credit"]:
                reasons = [s for s,v in (("ineligible",not r["eligible"]),("invalid",not r["valid"]),
                           ("unmatched",not r["match"]),("wrong",t["correct"] is False),
                           ("open",t["status"]=="open")) if v]
                require(reasons,"Missing reason")
                failed.append([r["packet"],r["p"],reasons])
        result[a] = dict(cost=costs[a]["unique"],received=len({(r["packet"],j) for r in rows if r["match"]
                             for j in range(7) if r["out"][a]["mask"]&(1<<j)}),
                         credit=sum(outcomes(rows,a)),complete=complete(rows),eligible_complete=complete(eligible),
                         status=dict(Counter(r["out"][a]["status"] for r in rows)),
                         minimum=sum(r["out"][a]["credit"] and r["out"][a]["minimum"] is True for r in eligible),
                         failures=failed)
    return dict(n=len(rows),eligible=len(eligible),packets=len({t["packet"] for t in rows}),
                eligible_packets=len({t["packet"] for t in eligible}),arms=result,
                strict=result["proposal"]["credit"]>result["high"]["credit"] if eligible else None)


def hindsight(groups,rows):
    # Conditional on the actual replies. Do not assign a value to unresolved masks.
    table = []
    for g in groups:
        use = [r for r in rows if r["packet"]==g["packet"] and r["eligible"] and r["valid"]]
        if not use:
            continue
        scores = []
        for j,k in combinations(range(7),2):
            mask = (1<<j)+(1<<k)
            labels = [r["answers"][mask] for r in use]
            scores.append(dict(sites=[j,k],certain=labels.count("decided"),
                               possible=len(use)-labels.count("ambiguous")))
        table.append(dict(packet=g["packet"],n=len(use),lower=max(t["certain"] for t in scores),
                          upper=max(t["possible"] for t in scores),scores=scores,
                          proposal=sum(outcomes(use,"proposal")),high=sum(outcomes(use,"high"))))
    return table


def grade(shared,write):
    import stress_score220 as stress
    import decide220
    import reach218 as reach
    from radius220 import bank
    key = "stress" if shared else "questions"
    names = (*TABLE,*DECISIONS,*REPLIES,key)
    prior.committed(*names)
    d = {k:prior.check(k+".json") for k in names}
    src = prior.pins(*SRC,*stress.SRC,*(k+".json" for k in names))
    choices = d["shared" if shared else "requests"]
    qs = choices["orders"]
    if shared:
        groups = choices["groups"]
        orders = d["radius"]["orders"]
        require(all(select((g["packet"],[r for r in orders if r["packet"]==g["packet"]]))==g for g in groups)
                and qs==expand(groups,orders),"Selection drift")
    prefix = "shared_" if shared else ""
    pairs = d["midpoint_matches"]["matches"]["fixed"]["pairs"]
    assignment = {j:d["waves"]["forms"][b]["index"] for b,j in pairs}
    refs = {f["index"]:f["ratios"] for f in d["direct"]["forms"]}
    cases = bank()
    tests = {(r["packet"],r["p"]):r for r in d[key]["rows"]}
    require(len(tests)==len(qs)==len(d[key]["rows"]),"Lost question")
    rows,clauses = [],set()
    answers = {}
    for a in ARMS:
        received = d[prefix+"reply_"+a]["rows"]
        if shared:
            per = {r["packet"]:r for r in received}
            require(len(per)==len(received)==len(groups),"Missing shared reply")
            received = [dict(per[q["packet"]],p=q["p"]) for q in qs]
        answers[a] = list(zip(received,d[prefix+"decisions_"+a]["rows"],strict=True))
        require(len(answers[a])==len(qs),"Lost decision")
    for h in range(len(qs)) if write else reversed(range(len(qs))):
        q = qs[h]
        i,p = q["packet"],q["p"]
        s,pol = cases[i]
        idx = d["results"]["report"]["midpoint"]["rows"][i]["index"]
        rec = dict(tests[i,p],level=q.get("level",1),match=assignment.get(i)==idx,
                   eligible=d["judgment"]["report"]["midpoint"]["rows"][i]["eligible"])
        require(not rec["eligible"] or rec["match"],"Bad assignment")
        if rec["valid"]:
            rec["price"] = stress.minimum(rec["answers"])
            require(rec["actual"]["status"]==d["evaluation"]["rows"][i]["menu"][str(p)]["status"],
                    "Direct label mismatch")
        x,aff = next((z,a) for k,z,a in reach.prefixes(s["fit"]["weights"]) if k==p)
        w = s["forecasts"]["primary"]
        radii = [rec["level"]*Q(r) for r in pol["disks"]["radii"]]
        with patch.object(stress,"item",stress.item if shared else decide220.payload):
            rec["out"] = {a:stress.compare(q,a,cases[i],*answers[a][h],assignment,refs,rec,aff,x,
                                            refs[idx],w,radii,clauses) for a in ARMS}
        rows.append(rec)
    if not write:
        rows.reverse()
    info = report(rows,choices["costs"])
    if shared:
        require(all(t["cost"]==2*len(groups) for t in info["arms"].values()),"Unmatched cost")
    table = hindsight(groups,rows) if shared else []
    print(prefix,info["n"],info["eligible"],[(a,d["cost"],d["credit"],len(d["complete"]))
                                             for a,d in info["arms"].items()],info["strict"])
    prior.finish(("shared_score" if shared else "original")+".json",src,write,summary=info,rows=rows,
                 clauses=sorted(clauses),hindsight=table,
                 scope="Conditional on valid guide disks and baseline eligibility. Hindsight uses actual "
                       "answers and cannot replace a prospective choice.")


def independent(stage,write):
    import cross220 as cross
    key,prefix = {"cross":("stress","stress_"),"pooled":("shared_score","shared_"),
                  "single":("original","")}[stage]
    def change(n):
        if n=="stress":
            return key
        return n.replace("stress_decisions_",prefix+"decisions_")
    def get(name):
        return prior.check(change(name[:-5])+".json")
    def save(name,src,mode,**payload):
        prior.finish(stage+".json",src,mode,**payload)
    names = tuple(change(k) for k in cross.DATA)
    def committed(*unused):
        prior.committed(*names)
    with patch.multiple(cross,check=get,finish=save,committed=committed,
                        SRC=(*cross.SRC,*(k+".json" for k in names))):
        cross.run(write)


if __name__=="__main__":
    args = options(__doc__,("stress","paired","geometry","original","shared","cross","pooled","single"))
    with route(),patch.object(prior,"COMMON",(*prior.COMMON,"disclose222.py")):
        if args.stage=="paired":
            import paired220
            paired220.run(args.write)
        else:
            prior.committed(*DECISIONS)
            if args.stage=="stress":
                import stress_score220
                stress_score220.run(args.write)
            elif args.stage=="geometry":
                import geometry220
                geometry220.run(args.write)
            elif args.stage in ("original","shared"):
                grade(args.stage=="shared",args.write)
            else:
                independent(args.stage,args.write)
