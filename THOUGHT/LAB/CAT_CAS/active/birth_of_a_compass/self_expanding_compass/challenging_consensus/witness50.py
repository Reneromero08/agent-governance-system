"""After grading, compare promoted clocks with a scalar reconstruction and hidden periods.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from collections import Counter,defaultdict
from blind50 import (seal,fetch,pin,HERE,require,checksum,lineage,vote,transform,
                     LONG,WINDOW,LIMIT)
from run50 import FIRST,N,READER,SCHOOL,worlds,files,NOVEL
from grade48 import CORE
from verify50 import scalar,candidates
from distances50 import counts


def actual(sides):
    # Find the shortest signed repetition of the complete generated tape.
    # This post-grade measurement is not an input to a deployed reader.
    for d in range(1,4*LIMIT+1):
        reverse = sides[0]^sides[d]
        if all(sides[t]^sides[t-d]==reverse for t in range(d,len(sides))):
            return d,1-2*reverse
    raise ValueError("no test period")


def inspect(entry,truth,feature,atoms,edits,level):
    table,n,bill,_ = entry["rows"]["learned"]
    info = entry["notes"]["learned"]
    trail,last = info["witness"],info["last"]
    require(checksum([trail,last])==info["trace"] and len(trail)+1==n,"trace")
    data = []
    prev = -1
    contrasts = []
    for t,a,s,f,ask,v,k in trail:
        require(prev<t<WINDOW-1 and a in (16,17),"chronology")
        prev = t
        z = transform((vote(a,s),(a,1024+s,2048+f)),edits)
        for site,fee,rel in atoms:
            if not z and (site,fee)==(s,f):
                z = rel*(2*a-33)
        require(ask==int(not z) and k==2*ask and (not v or ask),"access")
        if v:
            z = feature[2]*v
            contrasts.append([t,z])
        if z:
            require(z==2*truth[LONG-WINDOW+t]-1,"corrupt sign")
            data.append((t,z))
    require(len(data)==info["nonblank"] and contrasts==info["new"],"readings")
    cost = (sum(r[3] for r in trail)+last+sum(info["work"].values())+
            (2+len(edits)+3*len(atoms))*len(trail)+
            sum(x[1]!=y[1] for x,y in zip(trail,trail[1:])))
    require(cost==bill,"bill")
    if info["expanded"]:
        t = trail[info["start"]-1][0]
        broken = [(u,x) for u,x in data if u<=t]
        require(all(scalar(broken,d,p) is None for d in range(1,LIMIT+1) for p in (-1,1)),
                "expansion before refutation")
    for t,d,p,k,m in info["promoted"]:
        history = [(u,x) for u,x in data if u<t]
        require(len(history)==m,"wrong promotion time")
        choices = candidates(history,LIMIT,639)
        winner = max((score,-w,s) for (w,s),(score,hit) in choices.items() if hit>=level)
        require((k,-d,p)==winner,"false promotion")
    if table:
        p,c = table
        # Rotate back from the terminal job to the origin of the paid calendar.
        d = len(c)
        future = [(WINDOW-1+i,c[i%d]*p**(i//d%2)) for i in range(1,129)]
        require(counts(d,p,data,future)==(1,1),"forecast not forced under chosen width")
        require(scalar(data,d,p) is not None and len(scalar(data,d,p))==d,"incomplete")
    return data


def diagnose(mode):
    bank,ref = fetch("predict50")
    report,tag = fetch("results50")
    lesson,sha = fetch("school50")
    require(ref==report["source"] and bank["school"]==sha==SCHOOL and bank["reader"]==READER
            and bank["inputs"]==files(),"bank provenance")
    level = lesson["study"]["message"][0]
    feature,(atoms,_),_,params = lineage()
    records = []
    totals = defaultdict(Counter)
    for i,bag in enumerate(bank["archive"]):
        for name,sides in worlds(FIRST+10*i):
            part = bag[name]
            obs = inspect(part,sides,feature,atoms,params[0][1][0][1:],level)
            info = part["notes"]["learned"]
            pred = part["rows"]["learned"][0]
            groups = [name,"all"]
            if name in CORE:
                groups.append("core")
            if name in NOVEL:
                groups.append("novel")
            for group in groups:
                totals[group].update(cases=1,revealed=len(obs),written=int(bool(pred)),
                                     starts=int(info["expanded"]),promotions=len(info["promoted"]))
            if name not in (*NOVEL,"outside"):
                continue
            d,p = actual(sides)
            assignments = scalar(obs,d,p)
            require(assignments is not None,"truth not possible")
            holes = d-len(assignments)
            proposed = info["promoted"]
            widths = [row[1] for row in proposed]
            exact = any((r[1],r[2])==(d,p) for r in proposed)
            if not info["expanded"]:
                reason = "never_opened"
            elif not widths:
                reason = "silent"
            elif exact:
                reason = "primitive"
            elif any(w%d==0 for w in widths):
                reason = "multiple"
            else:
                reason = "other"
            for group in (("novel",name) if name in NOVEL else (name,)):
                totals[group].update({reason:1},missing=int(holes>0),free=holes,
                        resolved_without_release=int(not holes and not pred))
            records.append([i,name,d,p,holes,widths,reason,len(pred[1]) if pred else 0])
        if (i+1)%16==0:
            print("verified",i+1,flush=True)
    require(len(bank["archive"])==N and totals["all"]["cases"]==14*N,"coverage")
    for k in ("all","core","outside",*NOVEL,"novel","late","fair","interrupted"):
        print(k,dict(totals[k]),flush=True)
    seal("witness50",dict(source=ref,grade=tag,totals=totals,records=records,
          auditor=pin(HERE/"witness50.py"),scalar=pin(HERE/"verify50.py")),mode)


if __name__=="__main__":
    diagnose(sys.argv[1])
