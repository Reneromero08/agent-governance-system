"""Use only the trial location and eleven weights to predict when 41 can be measured.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh observer222.py choose --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from statistics import median

from band222 import prior, route, options, require, WIDTH, SEALED
from choose188 import blind_map
from cutoff222 import W, envelope, critical, width_at
from gauge220 import STEP, THRESHOLD, prepare, score
from range220 import target, ACC
from score198 import align
from sealed222 import DECISIONS

SRC = ("observer222.py","WINDOW222.md","cutoff222.py","range220.py","gauge220.py","box220.py",
       "normal220.py","choose188.py","../prime_observer.py","../node_guard/window.py","score198.py")
TRAINED = Q(740883535207399037229949049721,561200591758390818215124258940518400)
NAMES = ("fixed","trained","adaptive")


def train(archive):
    intervals = [(Q(r["start"]),Q(r["witness"]["cutoff"])) for r in archive if r["viable"]]
    return max((sum(a<e<=b for a,b in intervals),e) for _,e in intervals)


def supply(args):
    prior.committed(*SEALED,*DECISIONS,"catalogue")
    prior.frozen("WINDOW222.md")
    src = prior.pins(*SRC,"catalogue.json","eleven.json")
    packets = prior.check("eleven.json")["packets"]
    ordered = align(prior.check("catalogue.json")["forms"],packets,11)
    prior.finish("supplied.json",src,args.write,locations=[float(f["r"]) for f in ordered],
                 scope="One trial per transmitted packet. The reader is given no other catalogue data.")


def offer(matrix,edges,center,rival,e):
    if e is None:
        return dict(emit=False,reason="no width cutoff")
    out = dict(cutoff=str(e),emit=False)
    if center>=e:
        return dict(out,reason="center")
    if rival<e:
        return dict(out,reason="rival")
    if width_at(edges,e)>W:
        return dict(out,reason="width")
    l,h,_,_ = target(matrix,e)
    require(h-l==width_at(edges,e)<=W,"Projection mismatch")
    return dict(out,emit=True,interval=[str(l),str(h)],value=str((l+h)/2))


def predict(job):
    i,packet,r = job
    spec,receipt = prepare(packet,WIDTH)
    probes = [score(spec,a) for a in (r,r-STEP[0],r+STEP[0])]
    residual = [Q(q["results"]["37+41"]["absolute"]) for q in probes]
    matrix = [tuple(map(Q,line[:3])) for line in probes[0]["controls"]]
    edges = envelope(matrix)
    t,_ = critical(edges)
    d = min(residual[1:])
    choices = (THRESHOLD,TRAINED,None if t is None else min(t,d))
    return dict(packet=i,receipt=receipt,r=r,residual=list(map(str,residual)),
                arms={k:offer(matrix,edges,residual[0],d,e) for k,e in zip(NAMES,choices,strict=True)})


def choose(args):
    prior.committed("archive","supplied","eleven")
    if args.write:
        require(not (prior.HERE/prior.path("gauge.json")).exists(),"Local scoring already open")
    src = prior.pins(*SRC,"archive.json","supplied.json","eleven.json")
    count,e = train(prior.check("archive.json")["rows"])
    require((count,e)==(31,TRAINED),"Training changed")
    jobs = [(i,p,r) for i,(p,r) in enumerate(zip(prior.check("eleven.json")["packets"],
            prior.check("supplied.json")["locations"],strict=True))]
    rows = blind_map(predict,jobs,args)
    print("Predictions",len(rows),{a:sum(r["arms"][a]["emit"] for r in rows) for a in NAMES})
    prior.finish("adaptive.json",src,args.write,rows=rows,trained=str(e),historical=count,
                 scope="Conditional on one supplied location, using no hidden reference weights. "
                 "The interval is a prediction within the truncated model.")


def grade(args):
    names = ("adaptive","cutoff","gauge","catalogue","eleven")
    prior.committed(*names)
    src = prior.pins(*SRC,*(k+".json" for k in names))
    f = {k:prior.check(k+".json") for k in names}
    forms = align(f["catalogue"]["forms"],f["eleven"]["packets"],11)
    data = list(enumerate(zip(f["adaptive"]["rows"],f["cutoff"]["rows"],f["gauge"]["rows"],forms,strict=True)))
    rows = []
    for i,(a,c,g,v) in data if args.write else reversed(data):
        require(i==a["packet"]==c["packet"]==g["packet"] and c["index"]==v["index"]==g["index"]
                and a["r"]==float(v["r"]) and a["residual"]==[t["results"]["37+41"]["absolute"]
                for t in g["probes"][:3]],"Reader mismatch")
        refs = [Q(v[k][40]) for k in ("first","second")]
        outcomes = {}
        for k,b in a["arms"].items():
            if not b["emit"]:
                outcomes[k] = dict(emit=False,joint=False,accurate=False)
                continue
            lo,hi = map(Q,b["interval"])
            err = max(abs(Q(b["value"])-x) for x in refs)
            joint = c["in_box"] and Q(c["start"])<Q(b["cutoff"])
            inside = all(lo<=x<=hi for x in refs)
            require(not joint or (inside and err<=ACC),"Invalid conditional implication")
            outcomes[k] = dict(emit=True,joint=joint,inside=inside,accurate=err<=ACC,error=str(err))
        require(outcomes["adaptive"]["joint"]==c["viable"] and outcomes["fixed"]["joint"]==c["fixed"],
                "Missed or spurious cutoff window")
        rows.append(dict(packet=i,index=v["index"],arms=outcomes))
    if not args.write:
        rows.reverse()
    def stats(k):
        by = [r["arms"][k] for r in rows]
        emit = [z for z in by if z["emit"]]
        return dict(emit=len(emit),joint=sum(t["joint"] for t in emit),inside=sum(t["inside"] for t in emit),
                    accurate=sum(t["accurate"] for t in emit),
                    excluded=[i for i,t in enumerate(by) if t["emit"] and not t["joint"]],
                    outside=[i for i,t in enumerate(by) if t["emit"] and not t["inside"]],
                    median_error=str(median(Q(t["error"]) for t in emit)) if emit else None)
    summary = {k:stats(k) for k in NAMES}
    a,b,c = (summary[k] for k in NAMES)
    tests = dict(every=c["emit"]==len(rows),loss=bool(c["outside"]),gain=a["joint"]<b["joint"]<c["joint"],
                 accidental=c["accurate"]>c["joint"])
    print("Local",len(rows),{k:[v[t] for t in ("emit","joint","inside","accurate")]
                              for k,v in summary.items()},tests)
    prior.finish("observer.json",src,args.write,rows=rows,summary=summary,tests=tests,
                 scope="All admissions. Inclusion is a test of paired model residuals. Inside tests only the "
                       "41-axis closure. Accuracy compares each midpoint to both catalogue weights at 41.")


if __name__=="__main__":
    stages = dict(supply=supply,choose=choose,grade=grade)
    args = options(__doc__,tuple(stages))
    with route():
        require(1<=args.workers<=4,"Worker limit")
        stages[args.stage](args)
