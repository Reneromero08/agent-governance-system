"""Count successful and failed warnings with and without the two premises.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh score_warning.py history --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q

from digitbase import HERE, check, finish, options, pins, require
from queue216 import merge
from shift212 import P, PROBES
from warning224 import decision

SRC = ("score_warning.py","warning224.py","queue216.py","shift212.py","HEIGHT_TRANSFER224.md")
KEYS = ("sparse","selection","queue","strategy","reach","weights")


def stats(rows):
    alerts = [r for r in rows if r["warn"]]
    wrong = [r for r in rows if r["forced"]]
    def detail(group):
        return dict(n=len(group),eligible=sum(r["eligible"] for r in group),
                    bad_radius=sum(not r["radius"] for r in group),
                    bad_estimate=sum(not r["accurate"] for r in group),
                    sound=sum(r["premises"] for r in group),
                    sound_eligible=sum(r["eligible"] and r["premises"] for r in group))
    return dict(all=detail(rows),forced=detail(wrong),warnings=detail(alerts),
                hits=detail([r for r in alerts if r["forced"]]),
                false=detail([r for r in alerts if not r["forced"]]),
                silent=detail([r for r in wrong if not r["warn"]]),
                status=dict(Counter(r["status"] for r in rows)))


def run(args):
    transfer = args.stage=="transfer"
    bands = (224,) if transfer else (218,220,222)
    out = "score_warning_"+args.stage+".json"
    require(not args.write or not (HERE/out).exists(),"Existing output")
    inputs = [f"t{b}_{k}.json" for b in bands for k in KEYS]
    extra = ["t224_warnings.json"] if transfer else []
    study = [f"{k}_heights_{args.stage}.json" for k in ("two","check")]
    name = "height_menu_"+args.stage+".json"
    src = pins(*SRC,*inputs,*extra,*study,name)
    actual = check(study[0])["rows"]
    require(len(actual)==check(study[1])["rows"],"Incomplete cross-check")
    menu = check(name)["summary"]["all"]
    refs = {(r["band"],r["packet"],r["prime"]):r for r in actual}
    predictions,empty,rows = [],[],[]
    for b in bands if args.write else reversed(bands):
        data = {k:check(f"t{b}_{k}.json") for k in KEYS}
        ss,cc = data["sparse"]["rows"],data["selection"]["rows"]
        for v in (data["queue"],data["strategy"]["arms"]["midpoint"]):
            ss,cc = merge(v,ss,cc)
        jobs = list(enumerate(zip(ss,data["reach"]["rows"],data["weights"]["rows"],strict=True)))
        for i,(s,v,w) in jobs if args.write else reversed(jobs):
            require(s["packet"]==i==v["packet"] and s["abstained"]==v["abstained"],"Alignment")
            if s["abstained"]:
                empty.append([b,i])
                continue
            for p in PROBES:
                x = Q(s["fit"]["weights"][P.index(p)])
                d = decision(x,v["menu"][str(p)])
                submitted = v["chosen"]==p
                predictions.append(dict(packet=i,prime=p,submitted=submitted,**d))
                record = refs.pop((b,i,p))
                accurate = all(abs(x-Q(y))<=Q(3,100) for y in w["values"][str(p)])
                require(record["submitted"]==submitted,"Changed order")
                forced = record["full"]["kind"]=="wrong_only"
                premises = record["valid"] and accurate
                require(not d["warn"] or not premises or forced,"Conditional warning violated")
                rows.append(dict(band=b,packet=i,prime=p,eligible=record["eligible"],accurate=accurate,
                                 radius=record["valid"],premises=premises,forced=forced,submitted=submitted,
                                 warn=d["warn"],status=d["status"]))
    require(not refs and len(actual)==len(rows)==menu["total"],"Lost case")
    rows.sort(key=lambda r:(r["band"],r["packet"],r["prime"]))
    if transfer:
        frozen = check(extra[0])
        require(sorted(predictions,key=lambda r:(r["packet"],r["prime"]))==frozen["rows"]
                and sorted(i for b,i in empty)==frozen["abstentions"],"Forecast mismatch")
    summary = {}
    for k,group in (("primary",[r for r in rows if r["prime"]<=157]),
                    ("control",[r for r in rows if r["prime"]==163])):
        a = stats(group)
        summary[k] = dict(all_products=a,submitted=stats([r for r in group if r["submitted"]]))
        print(k,"hits",a["hits"],"false",a["false"]["n"],"missed",a["silent"]["n"])
    tests = dict(nonempty=menu["wrong_only"]>0,
                 pair=menu["high"]>menu["selected"] if menu["wrong_only"] else None,
                 five=menu["five"]==menu["wrong_only"] if menu["wrong_only"] else None,
                 warning=summary["primary"]["all_products"]["hits"]["sound_eligible"]>0)
    print("Tests",tests)
    finish(out,src,args.write,rows=rows,abstentions=sorted(empty),summary=summary,tests=tests,
           scope=("Transfer against frozen calls." if transfer else "Retrospective only.")+
                 " The guide and estimated weight share observations. Only the primary "
                 "sound eligible hits count toward the warning prediction.")


if __name__=="__main__":
    run(options(__doc__,("history","transfer")))
