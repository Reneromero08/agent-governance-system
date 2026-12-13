"""Cross-check feasibility cuts with independent 75-decimal complex interval arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cross218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from fractions import Fraction as Q

import mpmath as mp
from band218 import check, committed, finish, options, pins, require
from cross216 import PRIMES, TOL, inside, powers, real
from reach218 import read

SRC = ("cross218.py","cross216.py","reach218.py","evaluate218.py","interval218.py",
       "strategy.json","selection.json","queue.json","policy.json","catalogue.json","eleven.json",
       "sparse.json","direct.json","weights.json","reach.json","evaluation.json","interval.json","questions.json")
TAU = Q(1,10**5)
ACC = Q(3,100)


def dot(a,b):
    return a.real*b.real+a.imag*b.imag


def vector(m):
    return [[TOL.mpc(real(Q(x)),real(Q(y))) for x,y in row] for row in m]


def polynomials(bank,powers,targets,radii):
    # Build one complex numerator and denominator per site. mp.iv carries
    # its own transcendental enclosures. No integer root code is reused.
    slopes = [-d*z for d,z in zip(bank,powers,strict=True)]
    bases = [d*(1+z*z) for d,z in zip(bank,powers,strict=True)]
    tests = []
    for mesh in targets:
        for j,(t,r) in enumerate(zip(mesh,radii,strict=True),1):
            c,d = bases[j]*t,slopes[j]*t
            m,n = bases[0]-c,slopes[0]-d
            rr = real(r)**2
            tests.append((abs(n)**2-rr*abs(d)**2,dot(m,n)-rr*dot(c,d),abs(m)**2-rr*abs(c)**2))
    return tests


def loss(q,x):
    a,b,c = q
    t = real(x)
    return (a*t+2*b)*t+c


def validate(qs,span,v,counter):
    if v["status"]=="open":
        counter["open"]+=1
        return
    cert = v["certificate"]
    how = cert["kind"]
    counter[how]+=1
    if how=="pass":
        x = Q(v["value"])
        require(span[0]<=x<=span[1] and all(loss(t,x)<0 for t in qs),"Witness")
    elif how=="domain":
        require(span[0]>span[1],"Domain")
    elif how=="global":
        a,b,c = qs[cert["j"]]
        require(a>0 and a*c-b*b>0,"Single test")
    elif how=="point":
        require(span[0]==span[1] and loss(qs[cert["j"]],span[0])>0,"Point")
    else:
        x = Q(cert["cut"])
        def test(j,left):
            q = qs[j]
            a,b,_ = q
            slope = a*real(x)+b
            require(a>0 and loss(q,x)>0 and (slope<0 if left else slope>0),"Half-line")
        if how=="pair":
            j,k = cert["j"]
            test(j,True)
            test(k,False)
            if cert.get("essential"):
                require(j%7!=k%7 and len(cert["alone"])==7,"Merged sites")
                for l,y in enumerate(cert["alone"]):
                    require(span[0]<=Q(y)<=span[1] and all(loss(t,Q(y))<0 for t in qs[l::7]),"Necessity")
        else:
            require((how=="left" and x>=span[1]) or (how=="right" and x<=span[0]),"Direction")
            test(cert["j"],how=="left")


def verify_questions(record,bank,u,targets,center,r,qs,count):
    box = (Q(-2),Q(2))
    validate(qs,box,record["actual"],count)
    observed = record["actual"]["status"]
    for v in record["alternatives"]:
        z = vector(v["targets"])
        for m in z:
            require(all(abs(new-w)<=real(b)*abs(w) for new,w,b in zip(m,center[0],r,strict=True)),
                    "Alternative leaves disks")
        test = polynomials(bank,u,z,[TAU]*7)
        require(v["answer"]["status"]!=observed,"No change")
        validate(test,box,dict(v["answer"],certificate=v["certificate"]),count)
        for j in range(7):
            if v["same"]&(1<<j):
                # Membership via exact stored rational components, not approximate overlap.
                require(all(list(map(Q,z0[j]))==list(map(Q,z1[j])) for z0,z1 in
                            zip(record["meshes"],v["targets"],strict=True)),"A disclosed target changed")
            else:
                require(any(abs(w[j]-t[j])>0 for w,t in zip(z,targets,strict=True)),"No actual difference")
    for d in record["decisive"]:
        a = d["answer"]
        require(a["status"]==observed,"Opposite sufficient verdict")
        s = -1 if observed=="pass" else 1
        g = polynomials(bank,u,center,[TAU+s*(1+TAU)*b for b in r])
        test = [q if d["mask"]&(1<<(j%7)) else g[j%7] for j,q in enumerate(qs)]
        validate(test,box,dict(a,certificate=d["certificate"]),count)
    for m,outcome in enumerate(record["answers"]):
        hit = any(m&d["mask"]==d["mask"] for d in record["decisive"])
        miss = any(not m&v["changed"] for v in record["alternatives"])
        require(hit!=miss and outcome==("decided" if hit else "ambiguous"),"Mask classification")
        count["subsets"]+=1


def verify(i,job,z,counts,questions):
    packet,(s,pol),v,prior,ref,gap,meshes,known = job
    require(s["packet"]==v["packet"]==prior["packet"]==i and v["index"]==known["index"]==ref["index"],
            "Identity")
    fits = list(map(Q,s["fit"]["weights"][:len(PRIMES)]))
    targets = vector(meshes)
    center = vector([s["forecasts"]["primary"]])
    r = list(map(Q,pol["disks"]["radii"]))
    for row in targets:
        require(all(abs(t-w)<=real(u)*abs(w) for t,w,u in zip(row,center[0],r,strict=True)),"Radius")
    bank = [TOL.mpc(1) for _ in range(8)]
    accurate = True
    for n,(p,x,u) in enumerate(zip(PRIMES,fits,z,strict=True)):
        if p>31:
            references = list(map(Q,ref["values"][str(p)]))
        if p>=109:
            k = str(p)
            answer = v["menu"][k]
            qs = polynomials(bank,u,targets,[TAU]*7)
            if (i,p) in questions:
                rec = dict(questions[i,p],meshes=meshes)
                verify_questions(rec,bank,u,targets,center,r,qs,counts["queries"])
            box = (Q(-2),Q(2))
            validate(qs,box,dict(answer["answer"],certificate=answer["certificate"]),counts["gas"])
            require((all(loss(t,x)<0 for t in qs) if answer["original"]
                     else any(loss(t,x)>0 for t in qs)),"Original product")
            if accurate:
                span = max(box[0],max(references)-ACC),min(box[1],min(references)+ACC)
                validate(qs,span,v["joint"][k],counts["joint"])
            else:
                require(v["joint"][k].get("reason")=="earlier","Earlier failure")
                counts["joint"]["earlier"]+=1
            proposed = prior["menu"][k]
            sign = -1 if proposed["status"]=="pass" else 1
            guide = polynomials(bank,u,center,[TAU+sign*(1+TAU)*a for a in r])
            validate(guide,box,dict(proposed,certificate=answer["frozen"]),counts["guide"])
            if proposed["status"]=="pass":
                value = Q(proposed["value"])
                require(all(loss(t,value)<0 for t in qs) and answer["offer"]["passes"] and
                        answer["offer"]["joint"]==(accurate and all(abs(value-y)<=ACC for y in references)),
                        "Intervention")
            if p==163 and gap:
                require(all(t[0]>0 for t in qs),"Curvature")
                require(all(loss(t,Q(gap["point"]))<0 for t in qs),"Upper endpoint")
                if gap["fail"] is not None:
                    for b in gap["blockers"]:
                        require(loss(qs[7*b["mesh"]+b["site"]],Q(gap["fail"]))>0,"Lower endpoint")
                counts["brackets"]["positive" if gap["fail"] else "zero"]+=1
        if p>31:
            accurate = accurate and all(abs(x-y)<=ACC for y in references)
        bank = [d*(1-real(x)*t+t*t) for t,d in zip(u,bank,strict=True)]


def run(write):
    committed("interval","evaluation")
    src = pins(*SRC)
    TOL.dps = 75
    z = powers()
    inputs = read()
    evaluation = check("evaluation.json")["rows"]
    reach = check("reach.json")["rows"]
    gaps = {v["packet"]:v.get("refined") for v in check("interval.json")["rows"]}
    forms = check("catalogue.json")["forms"]
    packets = check("eleven.json")["packets"]
    direct = {t["index"]:t["ratios"] for t in check("direct.json")["forms"]}
    weights = check("weights.json")["rows"]
    questions = {(v["packet"],v["p"]):v for v in check("questions.json")["rows"]}
    counts = {k:Counter() for k in ("guide","gas","joint","brackets","queries")}
    jobs = list(enumerate(zip(packets,inputs,evaluation,reach,weights,strict=True)))
    for i,(packet,s,v,p,w) in (jobs if write else reversed(jobs)):
        form, = [r for r in forms if len(inside([Q(r["second"][a-1]) for a in PRIMES[:11]],packet))==11]
        verify(i,(packet,s,v,p,w,gaps[i],direct[form["index"]],form),z,counts,questions)
    for k in ("guide","gas","joint"):
        require(sum(counts[k].values())==10*len(inputs),"Omitted cutoff")
    require(counts["queries"]["subsets"]==128*len(questions),"Missing disclosure")
    print("Independent cross-check",counts,flush=True)
    finish("cross.json",src,write,digits=TOL.dps,mpmath=mp.__version__,counts=counts,
           scope="Reassigned states and independently reevaluated recorded cuts and witnesses with "
                 "mpmath intervals. Open guide decisions are counted. The data and analytic model are shared.")


if __name__=="__main__":
    run(options(__doc__).write)
