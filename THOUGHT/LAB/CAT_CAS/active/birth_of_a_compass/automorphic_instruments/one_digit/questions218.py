"""Disclose selected sites and construct indistinguishable completions for either outcome.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh questions218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

from band218 import check, committed, finish, options, pins, require
from cover210 import proof as arithmetic
from evaluate218 import certificate
from gas_boxes208 import SCALE
from order212 import engine
from prove210 import le
from reach218 import BOX, DATA, SRC as BASE, inputs, predict, prefixes, read, T
from score198 import align
from theory194 import proof
from verify_shift212 import relative

SRC = ("questions218.py","Disclosures.lean","QUESTIONS218.md","Reachable.lean","evaluate218.py",
       "direct.json","eleven.json","catalogue.json","reach.json","theory194.py","order212.py",
       "verify188.py","score198.py","cover210.py","prove210.py",*BASE)
FULL = (1<<7)-1


def sub(a,b):
    return a&b==a


def extreme(masks,up):
    return sorted(i for i in masks if not any((sub(i,j) if up else sub(j,i)) for j in masks if i!=j))


def complex_value(pair):
    return complex(*(float(Q(a+b,2*SCALE)) for a,b in pair))


def perturb(aff,x,target,radius,toward):
    # Floating-point directions generate candidates only. Recheck every
    # component with exact comparisons and outward product bounds.
    block = [complex_value(a)+float(x)*complex_value(b) for a,b in aff]
    out = []
    for w,r,d in zip(target,radius,block[1:],strict=True):
        center = complex(*w)
        diff = block[0]/d-center
        length = float(r)*abs(center)*(1-2**-22)
        if diff!=0:
            step = min(length,abs(diff)) if toward else -length
            center += step*diff/abs(diff)
        out.append([center.real,center.imag])
    return out


def replace(aff,mask,targets,guide,r,x,truth,possible,clauses):
    # Only unobserved sites can be changed. Seek an opposite answer even
    # if an alternative occurs only very near the disk boundary.
    bounds = possible["outer"].get("bounds")
    trial = []
    if bounds:
        a,b = map(Q,bounds)
        trial.extend([(a+b)/2,a,b])
    if truth["status"]=="pass":
        trial.append(Q(truth["value"]))
    trial.append(x)
    if bounds:
        trial.extend([a+(b-a)*Q(j,16) for j in range(1,16) if j!=8])
    for q in trial:
        alt = perturb(aff,q,guide,r,truth["status"]=="fail")
        current = [[t if mask&(1<<j) else alt[j] for j,t in enumerate(m)] for m in targets]
        values = [relative(alt[j],guide[j]) for j in range(7)]
        if not all(a<=b*b for a,b in zip(values,r,strict=True)):
            continue
        tests = inputs(aff,current,[T]*7)
        answer = predict(tests,tests,x)
        if answer["status"] in ("open",truth["status"]):
            continue
        cert = certificate(answer,tests,tests,BOX,clauses)
        for j,a in enumerate(values):
            if not mask&(1<<j):
                clauses.add(le(a,r[j]**2))
        same = sum(1<<j for j in range(7) if all(list(map(Q,t[j]))==list(map(Q,u[j]))
                   for t,u in zip(targets,current,strict=True)))
        require(sub(mask,same) and same!=FULL,"Distinguishability")
        return dict(same=same,changed=FULL^same,targets=current,answer=answer,certificate=cert)
    return None


def study(i,k,aff,x,targets,w,r,clauses):
    require(min(r)>0 and all(T>(1+T)*b for b in r),"Positive tolerances")
    valid = True
    for m in targets:
        for t,g,b in zip(m,w,r,strict=True):
            a = relative(t,g)
            valid &= a<=b*b
            if a<=b*b:
                clauses.add(le(a,b*b))
    if not valid:
        return dict(packet=i,p=k,valid=False)
    direct = inputs(aff,targets,[T]*7)
    truth = predict(direct,direct,x)
    require(truth["status"]!="open","Cannot label recorded targets")
    truth["certificate"] = certificate(truth,direct,direct,BOX,clauses)
    small,big = [inputs(aff,[w],[T+s*(1+T)*b for b in r]) for s in (-1,1)]
    def tests(mask,guide):
        return [q if mask&(1<<(j%7)) else guide[j%7] for j,q in enumerate(direct)]
    table = {}
    for mask in range(FULL+1):
        table[mask] = predict(tests(mask,small),tests(mask,big),x)
    sufficient = [m for m,q in table.items() if q["status"]!="open"]
    require(0 not in sufficient and FULL in sufficient and
            all(table[m]["status"]==truth["status"] for m in sufficient),"Disclosure mismatch")
    decisive = []
    for m in extreme(sufficient,False):
        cert = certificate(table[m],tests(m,small),tests(m,big),BOX,clauses)
        decisive.append(dict(mask=m,answer=table[m],certificate=cert))
    alternatives = []
    for m in sorted(table,key=lambda y:(-y.bit_count(),y)):
        if any(sub(d["mask"],m) for d in decisive) or any(sub(m,a["same"]) for a in alternatives):
            continue
        found = replace(aff,m,targets,w,r,x,truth,table[m],clauses)
        if found:
            alternatives.append(found)
    answers = []
    for m in range(FULL+1):
        ok = any(sub(d["mask"],m) for d in decisive)
        ambiguous = any(sub(m,v["same"]) for v in alternatives)
        require(not (ok and ambiguous) and (m not in sufficient or ok),"Inconsistent completion")
        require(ambiguous==any(not (m&v["changed"]) for v in alternatives),"Hitting set")
        answers.append("decided" if ok else "ambiguous" if ambiguous else "open")
    minimum = min(d["mask"].bit_count() for d in decisive)
    return dict(packet=i,p=k,valid=True,actual=truth,decisive=decisive,alternatives=alternatives,
                changed=[v["changed"] for v in alternatives],minimum=minimum,
                necessary=[j for j in range(7) if answers[FULL^(1<<j)]=="ambiguous"],
                largest_ambiguous=extreme([v["same"] for v in alternatives],True),
                counts=dict(Counter(answers)),answers=answers)


def run(write):
    committed(*DATA,"reach","direct")
    src = pins(*SRC)
    before = engine()
    laws = {name:proof(name,keys) for name,keys in (
            ("Disclosures",("hitting","forced","exactSet")),
            ("Reachable",("transfer","empty","left","right","conflict","displacement")))}
    forms = align(check("catalogue.json")["forms"],check("eleven.json")["packets"],11)
    meshes = {f["index"]:f["ratios"] for f in check("direct.json")["forms"]}
    bank = read()
    jobs = [(v["packet"],int(k)) for v in check("reach.json")["rows"] if not v["abstained"]
            for k,t in v["menu"].items() if t["status"]=="open"]
    rows,clauses = [],set()
    for i,k in (jobs if write else reversed(jobs)):
        s,p = bank[i]
        x,aff = next((x,a) for j,x,a in prefixes(s["fit"]["weights"]) if j==k)
        v = study(i,k,aff,x,meshes[forms[i]["index"]],s["forecasts"]["primary"],
                  list(map(Q,p["disks"]["radii"])),clauses)
        rows.append(v)
        if v["valid"]:
            print(i,k,v["counts"],v["necessary"],[d["mask"] for d in v["decisive"]],v["changed"],flush=True)
        else:
            print(i,k,"Invalid radius",flush=True)
    if not write:
        rows.reverse()
    ordered = sorted(clauses)
    cert = arithmetic({"cuts"+str(i):ordered[i:i+60] for i in range(0,len(ordered),60)}) if ordered else None
    require(before==engine(),"FormalGen drift")
    finish("questions.json",src,write,rows=rows,laws=laws,arithmetic=cert,engine=before,
           scope="Conditional on the disclosed numerical answers and independent target disks. "
                 "A mask sets one bit per site, disclosing both meshes. A witness proving ambiguity "
                 "need not correspond to a Maass state. No new prospective credit.")


if __name__=="__main__":
    run(options(__doc__).write)
