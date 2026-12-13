"""Test every recorded prime for a pivotal cell, retaining undecided subsets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pivot218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from unittest.mock import patch

from band218 import check, committed, finish, options, pins, require
from cells216 import EPS, interior, restrict
from cover210 import proof as arithmetic
from digitbase import micro
import face216 as face
from face216 import hull, mid
from gas_boxes208 import SITES, units
from order212 import engine
from prefix214 import LABELS, scan
from prove210 import le
from score198 import align
from theory194 import proof
from verify_shift212 import T

SRC = ("pivot218.py","PivotCell.lean","EulerFace.lean","face216.py","cells216.py","gas_boxes208.py",
       "gas_gap208.py","prefix214.py","interval218.py","cover210.py","verify188.py","verify_shift212.py",
       "score198.py","order212.py","theory194.py","prove210.py","interval.json","direct.json",
       "catalogue.json","eleven.json","weights.json","PIVOT_RESULT216.md")
FULL = tuple(range(11))
ALL = (1<<11)-1
ORDER = (0,ALL,*(1<<i for i in FULL),*(ALL^(1<<i) for i in FULL))


def point(x,boxes,ids,packet,targets):
    w = interior(list(x),boxes,packet,ids)
    target = [[[mid(v) for v in p] for p in mesh] for mesh in targets]
    verdict = scan([units(y,y) for y in w],
                   [[[units(y,y) for y in p] for p in mesh] for mesh in target])
    mask = sum(1<<j for j in FULL if micro(w[j])==packet[j])
    require(all(mask&(1<<j) for j in ids),"Witness escaped cell")
    return dict(weights=list(map(str,w)),targets=[[[str(v) for v in p] for p in m] for m in target],
                mask=mask,**verdict)


def measure(weights,targets,packet,mask):
    ids = [i for i in FULL if mask&(1<<i)]
    boxes = restrict(weights,packet,ids)
    product = scan([units(*v) for v in boxes],[[[units(*v) for v in p] for p in m] for m in targets])
    center = list(map(mid,boxes))
    points = [point(center,boxes,ids,packet,targets)]
    eliminated = [int(p) for p,v in product["menu"].items() if v["status"]=="fail"]
    faces = []
    for label,record in product["menu"].items():
        if record["status"]!="open":
            continue
        n = LABELS.index(int(label))+1
        # Try the largest box lower bound first, then all remaining readings.
        first = record["mesh"],record["worst_site"]
        sites = [(i,j) for i in range(len(targets)) for j in range(7)]
        for i,j in sorted(sites,key=lambda x:x!=first):
            site = targets[i][j]
            with patch.multiple(face,N=n,LABELS=LABELS[:n],J=j):
                reduced,steps = face.minimize(boxes[:n]+site)
            excluded = steps[-1]["loss"][0]>=0
            faces.append(dict(p=int(label),site=j,mesh=i,excluded=excluded,steps=steps))
            if excluded:
                eliminated.append(int(label))
                break
            w = list(map(mid,reduced[:n]))+center[n:]
            current = [list(m) for m in targets]
            current[i][j] = reduced[n:]
            require(all(a<=mid(v)<=b for v,(a,b) in zip(reduced[n:],site,strict=True)),"Target drift")
            candidate = point(w,boxes,ids,packet,current)
            points.append(candidate)
            if candidate["menu"][label]["status"]=="pass":
                break
    states = {t["verdict"] for t in points}
    excluded = len(eliminated)==len(product["menu"])
    require(len(set(eliminated))==len(eliminated) and not (excluded and "pass" in states),
            "Contradictory exclusion")
    status = ("excluded" if excluded else "mixed" if {"pass","fail"}<=states else
              "admits" if "pass" in states else "open")
    return dict(mask=mask,primes=[LABELS[i] for i in ids],box=product,faces=faces,points=points,
                eliminated=sorted(eliminated),status=status)


def lattice(rows):
    require([r["mask"] for r in rows]==list(ORDER),"Incomplete interventions")
    conflicts = [r["mask"] for r in rows if r["status"]=="excluded"]
    witnesses = {s:sorted({v["mask"] for r in rows for v in r["points"] if v["verdict"]==s})
                 for s in ("pass","fail")}
    def possible(mask,s):
        return any(mask&b==mask for b in witnesses[s])
    def ruled(mask):
        return any(mask&b==b for b in conflicts)
    def label(mask):
        yes,no = possible(mask,"pass"),possible(mask,"fail")
        require(not (ruled(mask) and yes),"Contradictory subset")
        return "excluded" if ruled(mask) else "mixed" if yes and no else "unresolved"
    pivot = [LABELS[i] for i in FULL if ruled(1<<i) and possible(ALL^(1<<i),"pass") and possible(ALL,"fail")]
    outcomes = [label(m) for m in range(ALL+1)]
    totals = Counter(outcomes)
    counts = {t:totals[t] for t in ("mixed","excluded","unresolved")}
    require(len(pivot)<=1 and (not pivot or counts=={"mixed":1024,"excluded":1024,"unresolved":0}),"Pivot law")
    return dict(counts=counts,pivotal=pivot,rejected=conflicts,witnesses=witnesses,
                full_failure=possible(ALL,"fail"),open=[m for m,t in enumerate(outcomes) if t=="unresolved"])


def evidence(rows,clauses):
    def verdict(v):
        lo,hi = map(Q,v["worst2"])
        require(0<=lo<=hi,"Enclosure order")
        if v["status"]=="pass":
            require(hi<T*T,"Pass")
            clauses.append(le(hi,T*T,True))
        elif v["status"]=="fail":
            require(lo>=T*T,"Fail")
            clauses.append(le(T*T,lo))
        else:
            require(v["status"]=="open" and lo<T*T<=hi,"Open")
            clauses.extend([le(lo,T*T,True),le(T*T,hi)])
    for row in rows:
        for obj in [row["box"],*row["points"]]:
            for v in obj["menu"].values():
                verdict(v)
        for f in row["faces"]:
            if f["excluded"]:
                for step in f["steps"]:
                    for j,side in step["fixed"]:
                        a,b = step["slopes"][j]
                        require((a>=0 if side==0 else b<=0),"Ambiguous slope")
                        clauses.append(le(Q(0),Q(a if side==0 else -b)))
                loss = f["steps"][-1]["loss"][0]
                require(loss>=0,"Exclusion")
                clauses.append(le(Q(0),Q(loss)))


def survey(weights,meshes,packet,padded,write):
    if padded:
        targets = [[[hull(v,Q(1,10**7)) for v in zip(a,b,strict=True)] for a,b in zip(*meshes,strict=True)]]
    else:
        targets = [[[ (x,x) for x in p] for p in m] for m in meshes]
    rows = [measure(weights,targets,packet,m) for m in (ORDER if write else reversed(ORDER))]
    if not write:
        rows.reverse()
    return dict(rows=rows,**lattice(rows))


def run(write):
    committed("interval")
    src = pins(*SRC)
    before = engine()
    laws = {k:proof(k,t) for k,t in [("PivotCell",("forget","pivot","mixed")),
                                    ("EulerFace",("difference","endpoint","opposite"))]}
    packets = check("eleven.json")["packets"]
    ordered = align(check("catalogue.json")["forms"],packets,11)
    references = check("weights.json")["rows"]
    direct = {r["index"]:r["ratios"] for r in check("direct.json")["forms"]}
    sole = check("interval.json")["sole"]
    clauses,rows = [],[]
    for i in (sole if write else reversed(sole)):
        form,w = ordered[i],references[i]
        require(w["index"]==form["index"] and len(packets[i])==11,"Identity")
        box = [hull([form[k][p-1] for k in ("first","second")] if p<=47 else w["values"][str(p)],EPS)
               for p in LABELS]
        meshes = [[list(map(Q,p)) for p in m] for m in direct[w["index"]]]
        row = dict(packet=i,index=w["index"])
        for mode in (["fixed","padded"] if write else ["padded","fixed"]):
            v = survey(box,meshes,packets[i],mode=="padded",write)
            row[mode] = v
            print(i,mode,v["counts"],v["pivotal"],"full failure",v["full_failure"],flush=True)
        rows.append(row)
    if not write:
        rows.reverse()
    for row in rows:
        for mode in ("fixed","padded"):
            evidence(row[mode]["rows"],clauses)
    print("Comparisons",len(clauses),flush=True)
    cert = arithmetic({"cells"+str(j):clauses[j:j+80] for j in range(0,len(clauses),80)}) if clauses else None
    require(engine()==before,"FormalGen drift")
    finish("pivot.json",src,write,rows=rows,engine=before,laws=laws,arithmetic=cert,
           scope="Reference-informed intervention, independent Cartesian boxes. Fixed tests both targets. "
                 "Padded permits one target vector anywhere in the padded hull. A failed witness must "
                 "fail all ten products. Closed intervals suffice for exclusion. Feasibility uses "
                 "actual points in the half-open cells. No spectral realizability is claimed.")


if __name__=="__main__":
    run(options(__doc__).write)
