"""Check post-disclosure certificates and minimum question costs after all decisions are frozen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh stress_score220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

from ask220 import ARMS
from band220 import check, committed, finish, options, pins, require
from decide220 import decide
from deliver220 import extract
from evaluate218 import certificate
from questions218 import study, FULL
from radius220 import item, SRC as BASE, bank, LEVELS
import reach218 as reach
from score220 import DECISIONS

DATA = (*DECISIONS,"radius","reach","direct","judgment","waves","midpoint_matches","evaluation",
        "stress_reply_proposal","stress_reply_high","results")
SRC = ("stress_score220.py","score220.py","questions218.py","evaluate218.py","verify_shift212.py",
       *BASE,*(k+".json" for k in DATA))


def minimum(answers):
    # Do not call the best known upper bound an optimum without
    # an opposite completion for every smaller mask.
    upper = min((m.bit_count() for m,y in enumerate(answers) if y=="decided"),default=None)
    lower = min(m.bit_count() for m,y in enumerate(answers) if y!="ambiguous")
    return dict(lower=lower,upper=upper,exact=upper==lower,
                best=[m for m,y in enumerate(answers) if y=="decided" and m.bit_count()==upper])


def compare(q,arm,case,reply,decision,matched,refs,rec,aff,x,targets,w,r,clauses):
    i,p = q["packet"],q["p"]
    require(reply==extract(q,arm,matched,refs),"Reply mismatch")
    require(decision==decide(item(q,arm,reply,case)),"Decision drift")
    status = decision["status"]
    mask = sum(1<<j for j in q[arm])
    report = dict(status=status,mask=mask,requested=len(q[arm]),received=len(reply["values"]),
                  credit=False,correct=None,minimum=None)
    if not rec["valid"] or not rec["match"]:
        return report
    require(status in ("pass","fail","open") and report["received"]==report["requested"],"Missing decision")
    direct = reach.inputs(aff,targets,[reach.T]*7)
    def mixed(sign):
        bound = [reach.T+sign*(1+reach.T)*b for b in r]
        guide = reach.inputs(aff,[w],bound)
        return [z if mask&(1<<(j%7)) else guide[j%7] for j,z in enumerate(direct)]
    a,b = mixed(-1),mixed(1)
    require(all(decision[k]==v for k,v in reach.predict(a,b,x).items()),"Mixed test drift")
    report["certificate"] = certificate(decision,a,b,reach.BOX,clauses)
    report["mask_result"] = rec["answers"][mask]
    if status!="open":
        correct = status==rec["actual"]["status"]
        if status=="pass":
            value = Q(decision["value"])
            correct &= all(reach.sign(poly,value)[1]<0 for poly in direct)
        report["correct"] = correct
        report["credit"] = correct and rec["eligible"]
        if correct:
            require(report["mask_result"]=="decided","Uncertified disclosure")
            price = rec["price"]
            if price["exact"] or price["upper"]<mask.bit_count():
                report["minimum"] = price["upper"]==mask.bit_count()
    return report


def pooled(rows):
    result = {}
    for i in sorted({r["packet"] for r in rows}):
        group = [r for r in rows if r["packet"]==i]
        labels = []
        for m in range(FULL+1):
            v = [r["answers"][m] for r in group]
            labels.append("ambiguous" if "ambiguous" in v else "decided" if all(y=="decided" for y in v) else "open")
        result[str(i)] = dict(**minimum(labels),endpoints=[r["p"] for r in group])
    return result


def summary(rows):
    good = [r for r in rows if r["eligible"] and r["valid"]]
    by_arm = {}
    for a in ARMS:
        arm = [r["out"][a] for r in rows]
        usable = [r["out"][a] for r in good]
        by_arm[a] = dict(requested=sum(x["requested"] for x in arm),received=sum(x["received"] for x in arm),
            credited=sum(x["credit"] for x in arm),status=dict(Counter(x["status"] for x in arm)),
            on_eligible=dict(Counter(x["status"] for x in usable)),
            exact=sum(x["credit"] and x["minimum"] is True for x in usable),
            excess=sum(x["credit"] and x["minimum"] is False for x in usable),
            wrong=[[v["packet"],v["p"]] for v in rows if v["out"][a]["correct"] is False])
    wins = Counter(tuple(r["out"][a]["credit"] for a in ARMS) for r in good)
    counts = {str(t):[sum(r["level"]==t for r in good),
                      *(sum(r["level"]==t and r["out"][a]["credit"] for r in good) for a in ARMS)] for t in LEVELS}
    joint = pooled(good)
    by_site = dict(Counter(j for r in good for j in r["necessary"]))
    tot = dict(Counter(y for r in good for y in r["answers"]))
    short = [r["out"]["proposal"] for r in good]
    tests = dict(needed=bool(good),strict=by_arm["proposal"]["credited"]>by_arm["high"]["credited"],
                 imperfection=any(x["status"]=="open" or x["minimum"] is False for x in short) if good else None)
    return dict(n=len(rows),eligible=len(good),invalid=sum(not r["valid"] for r in rows),
                missing=sum(not r["match"] for r in rows),packets=len(joint),arms=by_arm,
                costs=dict(Counter(r["price"]["upper"] for r in good)),levels=counts,necessary=by_site,
                pooled=joint,subsets=tot,by_credit={"".join(str(int(x)) for x in bits):v for bits,v in wins.items()},
                exact=sum(r["price"]["exact"] for r in good),tests=tests)


def run(write):
    committed(*DATA)
    src = pins(*SRC)
    d = {k:check(k+".json") for k in DATA}
    qs = d["radius"]["orders"]
    require(len(set((q["packet"],q["p"]) for q in qs))==len(qs),"Repeated question")
    forms = d["waves"]["forms"]
    matched = {j:forms[h]["index"] for h,j in d["midpoint_matches"]["matches"]["fixed"]["pairs"]}
    refs = {f["index"]:f["ratios"] for f in d["direct"]["forms"]}
    cases = bank()
    rows,clauses = [],set()
    replies = {a:d["stress_reply_"+a]["rows"] for a in ARMS}
    done = {a:d["stress_decisions_"+a]["rows"] for a in ARMS}
    require(all(len(v)==len(qs) for v in [*replies.values(),*done.values()]),"Incomplete replies")
    for h in range(len(qs)) if write else reversed(range(len(qs))):
        q = qs[h]
        i,p = q["packet"],q["p"]
        s,pol = cases[i]
        correct = d["results"]["report"]["midpoint"]["rows"][i]["index"]
        eligible = d["judgment"]["report"]["midpoint"]["rows"][i]["eligible"]
        target = refs[correct]
        w = s["forecasts"]["primary"]
        r = [q["level"]*Q(b) for b in pol["disks"]["radii"]]
        x,aff = next((z,a) for k,z,a in reach.prefixes(s["fit"]["weights"]) if k==p)
        rec = study(i,p,aff,x,target,w,r,clauses)
        rec.update(level=q["level"],eligible=eligible,match=matched.get(i)==correct)
        require(not eligible or rec["match"],"Credited wrong match")
        if rec["valid"]:
            rec["price"] = minimum(rec["answers"])
            require(rec["actual"]["status"]==d["evaluation"]["rows"][i]["menu"][str(p)]["status"],
                    "Independent truth disagreement")
        rec["out"] = {a:compare(q,a,cases[i],replies[a][h],done[a][h],matched,refs,rec,aff,x,target,w,r,clauses)
                      for a in ARMS}
        rows.append(rec)
    if not write:
        rows.reverse()
    stats = summary(rows)
    print({k:v for k,v in stats.items() if k!="pooled"},flush=True)
    print("Unique comparisons",len(clauses))
    finish("stress.json",src,write,rows=rows,summary=stats,clauses=sorted(clauses),
           scope="Hypothetical wider radii. Validity and eligibility are independent. Pooled costs assume "
                 "that the same site readings can be shared after the fact. No pooled credit.")


if __name__=="__main__":
    run(options(__doc__).write)
