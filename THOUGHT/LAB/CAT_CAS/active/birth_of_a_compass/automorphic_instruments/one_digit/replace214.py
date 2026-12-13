"""Intervene on just the final weight at 163 and enclose whole intervals around the comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replace214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q
from math import sqrt

from band214 import check, committed, finish, options, pins, require
from bracket212 import classify
from cover210 import proof as arithmetic
import digitbase
from gas_boxes208 import compare, enclose, factor, SITES, times, units
from gas_gap208 import bounds
from order212 import engine
from prove210 import le
from shift212 import P
from verify_shift212 import ratios, T

OLD = ("shift","shift_grade","shift_refs","direct")
DATA = ("sparse","queue","weights","direct","results","proofs")
SRC = ("replace214.py","LAST214.md","bracket212.py","gas_boxes208.py","gas_gap208.py",
       "verify_shift212.py","order212.py","shift212.py","cover210.py","prove210.py","verify188.py",
       *(k+".json" for k in DATA))
DEPTH = 14
MAXIMUM_ERROR = Q(3,100)


def inputs():
    prior = {k:digitbase.check("t212_"+k+".json") for k in OLD}
    old = prior["shift_grade"]
    require(old["valid"],"Prior panel")
    before = {x["index"]:x["ratios"] for x in prior["direct"]["forms"]}
    for i,(row,v,b) in enumerate(zip(old["rows"],prior["shift"]["rows"],prior["shift_refs"]["rows"],strict=True)):
        idx = row["index"]
        require(b["index"]==idx and i==row["packet"]==b["packet"] and not b["reference"]["faults"],"Old index")
        yield (212,i,idx,v["answers"]["108"]["weights"],b["reference"]["values"]["163"],before[idx],
               row["gas"]["108"]["163"]["maximum"]<1e-5,False)
    now = check("results.json")
    require(not now["health"]["faults"],"New panel")
    trials = check("sparse.json")["rows"]
    supplement = check("queue.json")
    j = supplement["packet"]
    require(trials[j]["abstained"],"Supplement drift")
    trials[j] = supplement["addition"]["sparse"]
    direct = {x["index"]:x["ratios"] for x in check("direct.json")["forms"]}
    for i,(f,row,refs) in enumerate(zip(trials,now["report"]["supplemented"]["rows"],
                                         check("weights.json")["rows"],strict=True)):
        idx = row["index"]
        require(i==row["packet"]==f["packet"] and idx==refs["index"] and not row["faults"],"New index")
        yield (214,i,idx,f["fit"]["weights"],refs["values"]["163"],direct[idx],163 in row["passed"],i==j)


def verdict(prefix,targets,a,b):
    base,*den = [times(x,factor(163,units(a,b),s)) for x,s in zip(prefix,SITES,strict=True)]
    certs = [compare(base,d,t) for mesh in targets for d,t in zip(den,mesh,strict=True)]
    require(len(certs)==14,"Missing site")
    status = classify(certs)
    # The largest lower bound and the largest upper bound bracket the worst site.
    lower,upper = map(max,zip(*(ratios(c) for c in certs),strict=True))
    return dict(status=status,low=str(a),high=str(b),max_error=[sqrt(float(lower)),sqrt(float(upper))],
                worst2=[str(lower),str(upper)])


def cover(prefix,targets,a,b,depth=0):
    v = verdict(prefix,targets,a,b)
    if depth==DEPTH or v["status"]!="open":
        return [v]
    mid = (a+b)/2
    return cover(prefix,targets,a,mid,depth+1)+cover(prefix,targets,mid,b,depth+1)


def evaluate(band,i,idx,weights,ref,meshes,passed,supplement):
    p = P.index(163)
    require(P[p-1]==157 and len(ref)==3,"Last factor")
    first = enclose(P[:p],[bounds([w],Q(0)) for w in weights[:p]])
    target = [[[bounds([x],Q(0)) for x in z] for z in mesh] for mesh in meshes]
    x = Q(weights[p])
    values = list(map(Q,ref))
    original = verdict(first,target,x,x)
    require(original["status"]==("pass" if passed else "fail"),"Changed fitted verdict")
    replacements = [verdict(first,target,w,w) for w in values]
    left,right = min(values)-MAXIMUM_ERROR,max(values)+MAXIMUM_ERROR
    parts = cover(first,target,left,right)
    require(Q(parts[0]["low"])==left and Q(parts[-1]["high"])==right and
            all(a["high"]==b["low"] for a,b in zip(parts,parts[1:])),"Coverage gap")
    labels = {r["status"] for r in parts}
    interval = ("mixed" if {"pass","fail"}<=labels else "open" if "open" in labels else next(iter(labels)))
    outcomes = {q["status"] for q in replacements}
    return dict(band=band,packet=i,index=idx,supplement=supplement,original=original,replacements=replacements,
                corrected=next(iter(outcomes)) if len(outcomes)==1 else "mixed",interval=interval,parts=parts,
                weight_error=float(max(abs(x-u) for u in values)),accurate=all(abs(x-u)<=MAXIMUM_ERROR for u in values))


def summarize(rows):
    def ids(a,b,test):
        return [r["packet"] for r in rows if r["original"]["status"]==a and r[test]==b]
    return dict(n=len(rows),original=dict(Counter(r["original"]["status"] for r in rows)),
                corrected=dict(Counter(r["corrected"] for r in rows)),interval=dict(Counter(r["interval"] for r in rows)),
                wrong_success=[r["packet"] for r in rows if not r["accurate"] and r["original"]["status"]=="pass"],
                lost=ids("pass","fail","corrected"),gained=ids("fail","pass","corrected"),
                excluded=ids("pass","fail","interval"),repaired=ids("fail","pass","interval"),
                leaves=sum(len(r["parts"]) for r in rows),
                open_leaves=sum(v["status"]=="open" for r in rows for v in r["parts"]))


def audit(rows):
    clauses = []
    for r in rows:
        for v in (r["original"],*r["replacements"],*r["parts"]):
            lo,hi = map(Q,v["worst2"])
            require(0<=lo<=hi,"Order")
            if v["status"]=="pass":
                require(hi<T*T,"Acceptance")
                clauses.append(le(hi,T*T,True))
            elif v["status"]=="fail":
                require(lo>=T*T,"Exclusion")
                clauses.append(le(T*T,lo))
            else:
                require(v["status"]=="open" and lo<T*T<=hi,"Unsettled")
                clauses.extend((le(lo,T*T,True),le(T*T,hi)))
    print("Endpoint inequalities",len(clauses),flush=True)
    return arithmetic({"last"+str(i):clauses[i:i+100] for i in range(0,len(clauses),100)})


def run(write):
    committed("results","proofs")
    src = dict(pins(*SRC),**digitbase.pins(*("t212_"+k+".json" for k in OLD)))
    jobs = list(inputs())
    rows = [evaluate(*job) for job in (jobs if write else jobs[::-1])]
    if not write:
        rows.reverse()
    stats = {k:summarize([r for r in rows if r["band"]==band and (extra or not r["supplement"])])
             for k,band,extra in (("prior",212,False),("registered",214,False),("supplemented",214,True))}
    require(len(rows)==69 and stats["registered"]["n"]==33,"Denominators")
    print(stats,flush=True)
    before = engine()
    require(before==check("proofs.json")["engine"],"FormalGen version")
    proof = audit(rows)
    require(before==engine(),"FormalGen changed")
    finish("last.json",src,write,rows=rows,summary=stats,arithmetic=proof,
           scope="Post-score intervention on the single coefficient at 163. All earlier estimates fixed. "
                 "Python encloses all sites on both meshes. Lean checks the supplied endpoint inequalities.")


if __name__=="__main__":
    run(options(__doc__).write)
