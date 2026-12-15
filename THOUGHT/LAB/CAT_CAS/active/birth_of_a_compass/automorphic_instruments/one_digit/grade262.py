"""Check all certified disks, cross-bindings, message codes and common-wave midpoints.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from math import isqrt
import numpy as np
from grade254 import load,check
from grade261 import UNIT,RADIUS
from grade260 import census
from worlds261 import system,series,D,ball,PRIME
from posterior260 import N,SCALE,tapes
from contour260 import Q
from disk262 import NM,TARGETS
from peel227 import lock,need,mode,digest,save,encoded

SRC = ("grade262.py","scout262.json","centroid262.json","fine262.json","pack262.json",
       "grade261.json","grade261.py","grade260.py","worlds261.json","worlds261.py",
       "posterior260.py","PLAN262.md","disk262.py","grade254.py","peel227.py")
A,B = UNIT//Q,UNIT//NM


def bound(a,b):
    return isqrt(sum((i-j)**2 for i,j in zip(a,b,strict=True)))+1+RADIUS


def center(g):
    return [v*A for v in g["center"]]


def contains(g,points,r):
    result = []
    for i,z in enumerate(points):
        d = sum((x-y)**2 for x,y in zip(z,center(g),strict=True))
        if d<(r*A-RADIUS)**2:
            result.append(i)
        else:
            need(d>(r*A+RADIUS)**2,"Enclosure straddles a circle")
    return result


def account(t,truth):
    points = [p["reference"] for p in truth["points"]]
    need(len(points)==truth["rectangle"]["count"] and
         (t["count"] is None or t["count"]==len(points)),"Whole rectangle")
    ids = []
    for g in t["groups"]:
        i, = contains(g,points,g["inner"])
        need(g["count"]==1 and g["profile"][0]["radius"]==g["inner"],"Multiplicity")
        for v in g["profile"]:
            need(v["margin"]>0 and contains(g,points,v["radius"])==[i],"Identity")
        ids.append(i)
    need(len(set(ids))==len(ids) and len(ids)==t["located"],"Duplicate")
    return ids


def archive(guess,fine,truth):
    need(truth["reference_unit"]==fine["unit"]==UNIT and truth["uncertainty"]==RADIUS
         and not truth["summary"]["problems"],"Reference")
    out = []
    for t,r,w in zip(guess["rows"][:-1],fine["rows"],truth["rows"],strict=True):
        need(t["input"]==r["coarse"] and r["fine"]==w["input"]==r["refit"]["input"],"Column")
        a,b = account(t,w),account(r["refit"],w)
        need(len(b)==len(w["points"]),"Fine completeness")
        records = []
        for g,i,c in zip(t["groups"],a,r["cases"],strict=True):
            ref = w["points"][i]["reference"]
            if c["index"] is not None:
                need(b[c["index"]]==i,"Wrong link")
            actual = bound(center(g),ref)
            proxy = c["proxy"]
            score = dict(root=i,proxy=None,naive=None)
            if proxy:
                up = bound(proxy,ref)
                need(up<=B*g["match"]["bound"],"Actual root outside forecast")
                lo = up-1-2*RADIUS
                need(lo>fine["radius"] or up<=fine["radius"],"Indeterminate control")
                score.update(proxy=up,naive=up<=fine["radius"])
                if c["forecast"]<c["was"]:
                    actual = up
            need(actual<=B*c["realized"] and c["realized"]<=c["forecast"],"Delivery")
            records.append(dict(**score,actual=actual,limit=c["forecast"]))
        out.append(dict(level=w["id"],coarse=t["input"],fine=w["input"],certificates=records,
                        initial=len(a),final=len(b),initial_circles=sum(len(g["profile"]) for g in t["groups"]),
                        final_circles=sum(len(g["profile"]) for g in r["refit"]["groups"])))
    wrong = []
    for j,t in enumerate(guess["rows"][:-1]):
        for i,w in enumerate(truth["rows"]):
            if i==j:
                continue
            pts = [p["reference"] for p in w["points"]]
            hits = [k for k,g in enumerate(t["groups"]) if len(contains(g,pts,g["inner"]))==1]
            if hits:
                wrong.append(dict(pilot=j,wave=i,hits=hits))
    return out,wrong


def challenge(t,mid):
    seals = load("worlds261.json")
    group, = [g for g in t["groups"] if g["count"]==2]
    need(group["center"]==mid["center"] and mid["input"]==t["input"] and
         seals["unit"]==UNIT and seals["root_error"]==RADIUS,"Double group")
    c,f,v,_,_ = system()
    receipts = []
    for record in seals["worlds"]:
        k = record["sign"]
        p = series({**c,PRIME:c[PRIME]+k*ball(D)*v},f)
        outer = census(p)
        need(outer["count"]==t["count"]==t["located"],"Challenge total")
        arcs = circles = 0
        for g in t["groups"]:
            for r in g["profile"]:
                disk = dict(center=g["center"],radius=r["radius"])
                a = census(p,disk)
                need(a["count"]==g["count"] and a["reverse"]==-g["count"],"Challenge group")
                circles += 1
                arcs += a["leaves"]
        points = record["reference"]
        need(contains(group,points,group["inner"])==[0,1],"Wrong cluster")
        total = [x+y for x,y in zip(*points,strict=True)]
        d2 = sum((u-2*v)**2 for u,v in zip(total,center(group),strict=True))
        distance = isqrt(d2)//2+1+RADIUS
        need(distance<=B*mid["midpoint"] and
             all(distance<=B*q["certified"] for q in mid["slopes"] if q["certified"] is not None),
             "Midpoint exceeded charge")
        receipts.append(dict(sign=k,upper=distance,circles=circles,arcs=arcs))
    # The same real-valued reply works at ALL times. Check the
    # displacement using the independently enclosed split roots.
    a,b = [w["reference"] for w in seals["worlds"] if w["sign"]]
    separation = min(bound(x,y)-2*RADIUS-1 for x in a for y in b)
    need(separation>2*B*TARGETS[0],"Witness insufficient")
    return dict(checks=receipts,cross_lower=separation)


def coding():
    data = load("pack262.json")
    w = data["width"]
    q = w//2
    raw = tapes()
    k = (raw+q)//w
    rem = raw-(k*w-q)
    top = (4*SCALE+q)//w
    need(w==2*q and 2*top<2**43 and 2**42<=2*top and 2**19<w<=2**20,"Code bounds")
    need(np.min(k)>=-top and np.max(k)<=top and np.min(rem)>=0 and np.max(rem)<w,"Range")
    # Separate coarse and fine streams. Use unsigned fixed-width codes.
    def roundtrip(values,bits):
        x = np.ascontiguousarray(values,dtype="<u8").view("u1").reshape(-1,8)
        plane = np.unpackbits(x,axis=1,bitorder="little")[:,:bits]
        coded = np.packbits(plane.ravel(),bitorder="little")
        back = np.unpackbits(coded,bitorder="little").reshape(-1,bits)
        r = np.packbits(np.pad(back,((0,0),(0,64-bits))),axis=1,bitorder="little")
        return r.view("<i8").reshape(raw.shape),coded.nbytes,digest(coded.tobytes())
    x,a,h1 = roundtrip(k+top,43)
    y,b,h2 = roundtrip(rem,20)
    need(np.array_equal((x-top)*w-q+y,raw) and 8*(a+b)==N*76*63,"Coding replay")
    return dict(index_bytes=a,residue_bytes=b,index_digest=h1,residue_digest=h2,
                readings=N*76,depth24=24*N*76,depth27=27*N*76)


def run():
    guess,fine,truth,mid = map(load,("scout262.json","fine262.json","grade261.json","centroid262.json"))
    for r in (guess,fine,truth,mid):
        check(r["inputs"])
    rows,wrong = archive(guess,fine,truth)
    pair, = mid["groups"]
    witness = challenge(guess["rows"][-1],pair)
    flat = [item for r in rows for item in r["certificates"]]
    s = dict(initial=len(flat),final=sum(r["final"] for r in rows),
             initial_circles=sum(r["initial_circles"] for r in rows),
             final_circles=sum(r["final_circles"] for r in rows),
             error_max=max(t["actual"] for t in flat),
             naive_passed=sum(t["naive"] is True for t in flat),
             naive_failed=sum(t["naive"] is False for t in flat),
             swaps=len(flat)*75,wrong=sum(len(p["hits"]) for p in wrong),
             wrong_complete=sum(len(p["hits"])==rows[p["pilot"]]["initial"] for p in wrong))
    f = fine["summary"]["targets"][0]
    s["predictions"] = dict(initial=s["initial"]>=300,additional=f["useful"]>=125,
        early=f["requested"]<76,delivery=f["forecasts"]==f["delivered"] and
        fine["summary"]["gate"]==76,midpoint=pair["midpoint"]<=TARGETS[0],
        refuse=pair["pair"]>TARGETS[0],future=pair["future"][0]["pair"]["depth"]<=38)
    print(s,witness,flush=True)
    return dict(summary=s,rows=rows,shifted=wrong,common=witness,unit=UNIT,coding=coding())


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("grade262.json",encoded(dict(inputs=src,**run())),write)
