"""Grade the sealed three-weight and projected forecasts against both comparison tuples.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh third224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q
from statistics import median
import subprocess

from band224 import prior, scope, require, options
from couple224 import strips, strict, project, T, W
from cover210 import proof as arithmetic
from normal220 import read
from order212 import engine
from score198 import align
from theory194 import proof
from third222 import trial, residual
from verify188 import find_lean_binary
from verify214 import threshold

KEYS = ("gauge","local","cutoff","trials","coupling","catalogue","eleven","window","observer")
SRC = ("third224.py","SharedProjection.lean","SharedFreedom.lean","third222.py","couple224.py",
       "trials224.py","score198.py","normal220.py","verify214.py","prove210.py","order212.py",
       "theory194.py","cover210.py","verify188.py",*(k+".json" for k in KEYS))
LAWS = {"SharedFreedom":("segment","bounded","free","omitted"),
        "SharedProjection":("zero","flip","sign","openRow","box","pair","common")}


def audit(g,l,c,f,forecast,comparison,clauses):
    def less(x,y,strictly=True):
        statement,ok = threshold(x,y,strictly)
        clauses.append(statement)
        return ok
    pred = forecast["prediction"]
    require(pred["accepted"] and l["accepted"][0] and forecast["probes"]==g["probes"]
            and forecast["packet"]==comparison["packet"]==g["packet"],"Expected strict centers")
    t = trial(g,l,c,f,T)
    require(all(pred[k]==t[k] for k in ("scores","reject","vertices")),"Triple decision drift")
    for p in ("41","43"):
        a,b = t["weights"][p],pred["weights"][p]
        require(all(a[k]==b[k] for k in ("interval","width","narrow"))
                and sum(map(Q,a["interval"]))==2*Q(b["midpoint"])
                and less(Q(a["width"]),W,False)==a["narrow"],"Extrema or width drift")
    mx = [tuple(map(Q,v)) for v in g["probes"][0]["controls"]]
    require(len(mx)==5 and all(len(v)==4 for v in mx),"Design")
    single,shared = strips(mx,T)
    endpoints = []
    for z,r in zip((-2,2),pred["endpoints"],strict=True):
        fixed = [(a+d*z,b,k) for a,b,k,d in mx]
        err = read(fixed,r["certificate"],2)
        face = project([(*line,T,0) for line in fixed])[0]
        pt = list(map(Q,r["point"]))
        require(z==r["z"]==pt[2] and pt[:2]==list(map(Q,r["certificate"]["weights"]))
                and err==Q(r["error"])==residual(mx,pt)
                and less(err,T)==face["fits"]==r["strict"],"Wrong endpoint")
        endpoints.append(face)
    free = all(r["fits"] for r in endpoints)
    require(free==pred["free"]==comparison["free"],"Freedom at 43")
    refs = []
    for j,tag in enumerate(("first","second")):
        x,y,z = (Q(f[tag][p-1]) for p in (37,41,43))
        require(max(abs(x),abs(y),abs(z))<=2,"Reference box")
        err = residual(mx,(x,y,z))
        zero = residual(mx,(x,y,Q(0)))
        independent = strict(single,(x,y))
        common = strict(shared,(x,y))
        direct = less(err,T)
        at_zero = less(zero,T)
        require(err==Q(t["reference_error"][j]) and common==(t["free"][j] is not None)
                and (common or not (direct or at_zero)) and (independent or not common),"Coverage order")
        refs.append(dict(independent=independent,shared=common,zero=at_zero,actual=direct,
                         actual_error=str(err),zero_error=str(zero)))
    covered = {k:all(r[k] for r in refs) for k in ("independent","shared","zero","actual")}
    require((t["previous"],t["restored"],t["included"])==
            (covered["zero"],covered["shared"],covered["actual"]),"Tuple coverage")
    sharp = comparison["sharp"]
    require((sharp["zero"] and covered["zero"])==c["fixed"] and
            (sharp["shared"] and covered["actual"])==t["joint"],"Joint decision")
    exclusions = [not less(Q(v),T) for v in t["scores"][1:]]
    require(all(exclusions)==t["reject"],"Rival decision")
    need = not any(r["zero"] for r in refs)
    return dict(**t,refs=refs,coverage=covered,sharp=sharp,fixed=c["fixed"],ends=endpoints,
                unrestricted=free,both_require_nonzero=need,paradox=free and need and t["joint"])


def tally(rows):
    n = len(rows)
    keys = ("included","previous","restored","reject","joint","fixed","impossible",
            "unrestricted","both_require_nonzero","paradox")
    totals = {k:sum(r[k] for r in rows) for k in keys}
    recovered = [r["packet"] for r in rows if r["impossible"] and r["joint"]]
    by = {}
    for p in ("41","43"):
        w = [r["weights"][p] for r in rows]
        by[p] = {k:sum(v[k] for v in w) for k in ("inside","midpoint","accurate","narrow")}
        by[p]["median_width"] = str(median(Q(v["width"]) for v in w)) if w else None
    fit = {k:sum(r["coverage"][k] for r in rows) for k in ("zero","independent","shared","actual")}
    joint = {k:sum(r["sharp"][k] and r["coverage"][k] for r in rows)
             for k in ("zero","shared","independent")}
    return dict(n=n,**totals,restorations=recovered,coverage=fit,conditional=joint,weights=by,
                missing=[r["packet"] for r in rows if not r["joint"]],
                endpoints=dict(Counter(str(sum(v["fits"] for v in r["ends"])) for r in rows)))

def run(args):
    prior.committed(*KEYS)
    src = prior.pins(*SRC)
    d = {k:prior.check(k+".json") for k in KEYS}
    before = engine()
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require(before==d["window"]["engine"] and "version 4.35.0," in ver and
            Q(d["gauge"]["cutoff"])==Q(d["trials"]["cutoff"])==T,"Settings")
    laws = {k:proof(k,v) for k,v in LAWS.items()}
    forms = align(d["catalogue"]["forms"],d["eleven"]["packets"],11)
    jobs = list(zip(d["gauge"]["rows"],d["local"]["rows"],d["cutoff"]["rows"],forms,
                    d["trials"]["rows"],d["coupling"]["rows"],strict=True))
    clauses = []
    rows = [audit(*job,clauses) for job in (jobs if args.write else reversed(jobs))]
    rows.sort(key=lambda t:t["packet"])
    n = len(rows)
    require(n>=10 and [r["packet"] for r in rows]==list(range(n)),"Inventory")
    summary = tally(rows)
    conditional = tally([r for r in rows if r["unrestricted"]])
    tests = dict(fraction=10*summary["joint"]>=9*n,gain=summary["joint"]>summary["fixed"],
                 restoration=bool(summary["restorations"]),half=2*summary["paradox"]>=n)
    for a,b,strict in ((9*n,10*summary["joint"],False),(summary["fixed"],summary["joint"],True),
                       (0,len(summary["restorations"]),True),(n,2*summary["paradox"],False)):
        clauses.append(threshold(Q(a),Q(b),strict)[0])
    clauses.sort()
    certs = [arithmetic({"test"+str(i):clauses[i:i+28] for i in range(j,min(j+420,len(clauses)),28)})
             for j in range(0,len(clauses),420)]
    require(sum(sum(c["counts"].values()) for c in certs)==len(clauses) and engine()==before,
            "Wrong receipt inventory")
    print(summary,tests,flush=True)
    prior.finish("third.json",src,args.write,version=ver,engine=before,laws=laws,arithmetic=certs,
                 comparisons=len(clauses),rows=rows,summary=summary,free_subset=conditional,tests=tests,
                 scope="Local trial with supplied locations. Strict feasibility is distinct from closed width. "
                       "Joint uses both actual triples. Conditional allows a separate completion for each "
                       "reference pair. Lean proves rational laws and checks supplied comparisons. "
                       "Python builds the data and checks the reductions, projections and optima.")


if __name__=="__main__":
    with scope():
        run(options(__doc__))
