"""Check every true reference and score the sealed predictions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

from collections import Counter
from hashlib import sha256
from flint import arb,ctx

from bound235 import load,pins
from read236 import P,UNIT
from read237 import boxes,reports
from rank237 import ARMS,VISITS,summary
from tag237 import third_interval
from grade233 import local
from grade235 import order,hashword as old_word
from grade236 import indices as old_ids,truth
from confirm236 import marker
from peel227 import need,digest,encoded,save,mode,lock

REG = "bdd93a6713cfc55652501fdd4294b7167cc8717e85d36a776bc5b506cbfa276b"
SRC = ("stream237.json","tag237.json","read237.json","register237.json","read237.py",
       "stream237.py","tag237.py","rank237.py","bound235.json","bound236.json",
       "instrument233.json","grade235.py","grade236.py","grade233.py","confirm236.py",
       "correlate233.json","blind235.json","read236.py","peel227.py")


def word(tag,j):
    return sha256(bytes.fromhex(REG)+tag.encode()+j.to_bytes(4,"big")).hexdigest()


def ids(k,i):
    if k=="picard":
        return old_ids(k,i)
    if k=="replay":
        return [order(f"triple{i}."+s,3) for s in ("a","b")]
    return [sorted(range(3),key=lambda j:word(k+str(i)+"."+s,j)) for s in ("a","x","y")]


def params(k,i):
    w = old_word("coeff",i) if k=="replay" else word(k+".angles",i)
    a,b = (int(w[h:h+4],16)%128+1 for h in (0,4))
    if k=="faint":
        b = 128
    f,g = 4*a*arb.pi()/arb(13).log(),4*b*arb.pi()/arb(5).log()
    return dict(balanced=18000,faint=18500,replay=9000)[k]+4*i,(f,g,-f-g)


def ref(k,i):
    if k=="picard":
        return truth(k,i)
    l,t = params(k,i)
    return [local(l,v)["gaps"][:3] for v in t]


def inside(bounds,interval):
    a,b = bounds
    l,h = interval
    need(a<=l<=h<=b,"Missed enclosure")


def streams(k,group,decisions,readers,ds):
    minimum,counts = Counter(),Counter()
    for i,(row,trial) in enumerate(zip(group,decisions,strict=True)):
        a,x,y = ids(k,i)
        bit = marker(a,x,y)
        refs = ref(k,i)
        A,X,Y = boxes(row,readers)
        for j in range(3):
            for t in range(2):
                inside(A[j][t],refs[a[j]][t])
            inside(X[j],refs[x[j]][0])
            inside(Y[j],refs[y[j]][1])
        cols = reports(ds,row[3])
        for d,col,slots,changed in zip(ds,cols,trial["cover"],trial["different"],strict=True):
            minimum[str(len(slots))] += 1
            counts["two_exact"] += 1-changed
            need(1<=len(slots)<=6 and (len(slots)<=2)==(not changed),"Cover")
            # The sorted true intervals enclose the sorted values even at ties.
            intervals = []
            for xx,(l,h),*_ in refs:
                left,right = sorted(v*d["c"] for v in xx)
                intervals.append((left+l*UNIT,right+h*UNIT))
            lows,highs = [sorted(vals) for vals in zip(*intervals)]
            for w in col:
                for z,l,h in zip(sorted(w),lows,highs,strict=True):
                    inside(((z-d["cap"])*UNIT,(z+d["cap"])*UNIT),(l,h))
            need(len(col)==VISITS and summary(col)==summary([col[h] for h in slots]),"Storage")
        one,eight,full = trial["traces"]
        alt = trial["alternative"]
        for name,(good,bad) in zip(("one","eight","all","two"),(one,eight,full,alt),strict=True):
            need(good & bit,"True witness lost")
            counts[name] += int(not bad)
        for j in range(2):
            need((one[j]&eight[j])==eight[j] and (eight[j]&full[j])==full[j]
                 and (alt[j]&full[j])==full[j],"Lost monotonicity")
        counts["two_changed_mask"] += int(alt!=full)
        counts["two_changed_sign"] += int(bool(alt[1])!=bool(full[1]))
        counts["rows"] += 1
    return dict(stats=counts,cover=minimum)


def tag_scores(k,calls,design,prior):
    z = Counter()
    for i,(raw,c) in enumerate(calls):
        a,x = ids(k,i)[:2]
        refs = ref(k,i)
        for rows,idx in zip(raw[1],(a,x),strict=True):
            for row,j in zip(rows,idx,strict=True):
                inside(third_interval(row,design),refs[j][2])
        # The fault y_i -> y_(i+1) happened before the archived display permutation.
        step = x.index((x[0]+1)%3)
        need(all(x[(j+step)%3]==(x[j]+1)%3 for j in range(3)),"Cycle")
        good,broken = c[0],c[step]
        if k=="replay":
            need(broken["xy"]=={0:3,1:1,-1:2,2:0}[prior[i][0]["joint"]],"Replay changed")
        need(good["xy"]&1 and good["three"]&1,"Lost intact match")
        for j,row in enumerate(c):
            pi = P.index(tuple((h-j)%3 for h in range(3)))
            need(row["tag"][0]>>pi&1 and row["tag"][1]&1 and row["same"]==[63,3],
                 "Tag control")
            need(row["suspect"][1]&1 and row["z"]&1,"Lost third match")
        z["n"] += 1
        z["clean_xy"] += int(good["xy"]==1)
        z["clean_three"] += int(good["three"]==1)
        z["old_wrong"] += int(broken["xy"]==2)
        z["tag_reject"] += int(not broken["tag"][0]&1)
        z["tag_reject_wrong"] += int(not broken["tag"][0]&1 and broken["xy"]==2)
        z["tag_unique"] += int(broken["tag"][0].bit_count()==1)
        z["tag_orient"] += int(broken["tag"][1]==1)
        z["z_alone"] += int(broken["z"]==1)
        z["three_detect"] += int(broken["three"]==0)
        z["three_wrong"] += int(broken["three"]==2)
        z["three_correct_link_broken"] += int(broken["three"]==1)
        z["three_position"] += int(sum(bool(v) for v in broken["suspect"])==1)
        z["three_orient"] += int(not any(v&2 for v in broken["suspect"]))
    return z


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {p:digest(lock(p)) for p in SRC}
    src.update(pins("grade237.py"))
    need(src["register237.json"]==REG,"Registration")
    raw,calls,extra = load("stream237.json"),load("read237.json"),load("tag237.json")
    readers = load("bound235.json")["readers"]
    ds = [load("bound236.json")["options"][h] for h in ARMS]
    prior = load("blind235.json")["results"]["clean"]["fault"]
    design = load("instrument233.json")["bob"][6]
    result = {}
    for k,vals in raw["samples"].items():
        s = streams(k,vals,calls["calls"][k],readers,ds)
        result[k] = s
        print(k,s,flush=True)
    tags = {}
    for k,vals in extra["calls"].items():
        tags[k] = tag_scores(k,vals,design,prior)
        print(k,tags[k])
    save("grade237.json",encoded(dict(inputs=src,memory=result,tags=tags)),write)


if __name__=="__main__":
    run(mode())
