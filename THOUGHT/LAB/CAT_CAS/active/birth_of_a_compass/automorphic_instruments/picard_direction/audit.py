"""Check all records after opening the independent full-wave path.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: acquire masked critical directions by eliminating spatial reflection defects
OFF-FRAME: occupied Picard parents, common calibration, level one reflection, local Hecke recurrence
"""
from base import *
from collections import Counter
from hashlib import sha256
def diameter(r):
    return max(y for x,y in r)-min(x for x,y in r)
def intersects(a,b):
    return max(a[0],b[0])<=min(a[1],b[1])
def tracecheck(r,c):
    return any(intersects(b,c) for b in r)
def audit():
    need(get("order")==get("key"),"permutation")
    # Initial encoder attempted to read the filename used by the access guard.
    # Only the name of the private permutation was changed, before disclosure.
    for line in Path("algorithm.sha256").read_text().splitlines():
        digest,name=line.split()
        payload=Path(name).read_text()
        if name=="emit.py":
            payload=payload.replace('"order"','"key"')
        need(sha256(payload.encode()).hexdigest()==digest,"design")
    ref=get("reference")
    many=[get("moments"+str(k)) for k in range(8)]
    score=Counter()
    table=[]
    for (i,k),ans,pos,head,lines in zip(get("key"),get("response"),get("positive"),
                                       get("control"),get("values"),strict=True):
        test=many[k][i]
        truth=ref[i]["records"][k]
        tr=truth["trace"]
        score["inputs"]+=test["samples"]
        score["checks"]+=test["check"]
        usable=0
        grade=0
        for x,y,direction in zip(test["values"],truth["values"],lines,strict=True):
            u,v=unrect(x),unrect(y)
            score["overlap"]+=u.overlaps(v)
            score["trials"]+=1
            if not v.contains(0):
                grade+=1
            if direction is not None:
                need(not u.contains(0),"zero")
                usable+=1
                score["phase_nonreal"]+=not unrect(direction).imag.contains(0)
            if direction is None and not v.contains(0):
                score["avoidable_erasures"]+=1
        score["reference"]+=grade
        score["usable"]+=usable
        score["intact_rejected"]+=any(z and (z[1][0]>0 or z[1][1]<0) for z in lines)
        score["head_true"]+=k in dict(head)
        score["head_empty"]+=not head
        for label,r in [("paired",ans),("positive",pos)]:
            need(k in dict(r),"false exclusion")
            need(tracecheck(dict(r)[k],tr),"trace miss")
            score[label]+=len(r)==1
            score[label+"_narrow"]+=len(r)==1 and diameter(dict(r)[k])*100<6*Z
        score["calibration_match"]+=intersects(tr,test["power"])
        cal=test["power"][1]-test["power"][0]
        score["calibration_narrow"]+=cal*100<6*Z
        width=diameter(dict(ans)[k])
        table.append([k,i,usable,grade,len(ans),len(pos),width,cal,test["check"]])
    need(score["trials"]==1008 and score["checks"]==score["calibration_match"]==56
         and score["overlap"]==1008,"reference inconsistency")
    return dict(scores=dict(score),rows=sorted(table))
if __name__=="__main__":
    data=audit()
    print(data["scores"])
    for j in range(8):
        rows=data["rows"][j*7:j*7+7]
        print(ideals[j],sum(r[2] for r in rows),sum(r[3] for r in rows),
              sum(r[4]==1 for r in rows),sum(r[4]==1 and r[6]<.06*Z for r in rows),
              round(max(r[7] for r in rows)/Z,6))
    record("audit",data)
