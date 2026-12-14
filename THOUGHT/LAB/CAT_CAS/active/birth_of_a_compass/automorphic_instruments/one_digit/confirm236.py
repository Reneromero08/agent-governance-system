"""Check true discrete witnesses and score common-state contraction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh confirm236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from hashlib import sha256
from flint import arb,ctx
from read236 import P,UNIT
from grade236 import indices
from grade233 import local
from common236 import prepare
from blind236 import SETS,packets
from repeat236 import NEW
from bound235 import load,pins
from peel227 import lock,digest,need,encoded,mode,save

REG = "77595b872b2844f79cc6fb770cc123d5517baa70"
SRC = ("repeat236.json","repeat236.py","common236.py","panel236.json","panel235.json",
       "grade236.json","grade236.py","bound235.json","bound236.json","read236.py",
       "grade233.py","grade235.py","panel234.py","grade230.py","correlate233.json",
       "blind236.py","read235.py","peel227.py","COMMON_PLAN236.md")


def hashword(tag,j):
    return sha256(bytes.fromhex(REG)+tag.encode()+j.to_bytes(4,"big")).hexdigest()


def new_reference(k,i,packet,readers,options,pressure):
    def shuffle(tag):
        return sorted(range(3),key=lambda j:hashword(k+str(i)+"."+tag,j))
    h = hashword(k+".frequency",i)
    a = int(h[:4],16)%128+1
    b = int(h[4:8],16)%128+1 if k=="normal" else 128
    f = 4*a*arb.pi()/arb(13).log()
    g = 4*b*arb.pi()/arb(5).log()
    p = (17000 if k=="normal" else 17500)+4*i
    refs = [local(p,z)["gaps"][:2] for z in (f,g,-f-g)]
    if k=="faint":
        need(max(map(abs,refs[1][1]))<185*10**9,"Faint condition")
    alice,u,v = map(shuffle,("a","x","y"))
    boxes,xs,ys,_ = prepare(packet,readers,options,pressure)
    for n in range(3):
        for (lo,hi),(l,r) in zip(boxes[n],refs[alice[n]],strict=True):
            need(lo<=l<=r<=hi,"Alice")
        for (lo,hi),(l,r) in [(xs[n],refs[u[n]][0]),(ys[n],refs[v[n]][1])]:
            need(lo<=l<=r<=hi,"Bob")
    for j,opt in enumerate(options):
        # Independently re-evaluate both stress and rounding of the raw log pair.
        for n,(l,r) in zip(shuffle("z"+str(j)),packet[3][j],strict=True):
            xx,(yl,yh) = refs[n]
            lo,hi = sorted(opt["c"]*x for x in xx)
            z = l-r
            if pressure:
                z -= (1 if z>=0 else -1)*1898000000
            raw = z*opt["q"]
            val,remainder = divmod(raw,2*10**14)
            val += int(remainder>10**14 or remainder==10**14 and val%2)
            need(hi+yh*UNIT<=(val+opt["cap"])*UNIT and
                 (val-opt["cap"])*UNIT<=lo+yl*UNIT,"Mixed reading")
    return alice,u,v


def marker(a,x,y):
    i = P.index(tuple(y.index(k) for k in x))
    j = P.index(tuple(a.index(k) for k in x))
    return 1<<(6*i+j)


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {p:digest(lock(p)) for p in SRC}
    src.update(pins("confirm236.py"))
    data = load("repeat236.json")
    need(data["seed"]==REG,"Seed")
    old,prior = load("panel236.json"),load("panel235.json")
    readers,opts = load("bound235.json")["readers"],load("bound236.json")["options"]
    previous = load("grade236.json")["results"]
    stats = {}
    for k in (*NEW,*SETS):
        group = data["fresh"][k] if k in NEW else list(packets(old,prior,k))
        results = {}
        for tag,signals in data["forecasts"][k].items():
            totals = [0]*5
            extra,removed,shift,failed = [],[],[],[]
            corrected = 0
            for i,(r,(arms,(pos,neg))) in enumerate(zip(group,signals,strict=True)):
                ids = (new_reference(k,i,r,readers,opts,tag=="pressure") if k in NEW
                       else indices(k,i))
                bit = marker(*ids)
                need(all(b&bit for b in pos),"Discarded true witness")
                for masks in (pos,neg):
                    a,b,c,d,e = masks
                    need(a|b|c==a and d==b&c and e|d==d,"Contraction")
                need(opts[arms[0]]["c"]*opts[arms[1]]["c"]<0,"Slope signs")
                if k not in NEW:
                    earlier = previous[tag]["rows"][k][i]
                    need(arms[0]==earlier["first"],"First setting")
                    corrected += int(earlier["trust"]==2 and not neg[4])
                if neg[3] and not neg[4]:
                    extra.append(i)
                if neg[3]!=neg[4]:
                    removed.append(i)
                if not neg[3] and neg[1] and neg[2]:
                    shift.append(i)
                if neg[4]:
                    failed.append(i)
                totals = [n+int(not v) for n,v in zip(totals,neg,strict=True)]
            record = dict(n=len(group),counts=totals,continuous_gain=extra,pruned=removed,
                          discrete_gain=shift,withheld=failed,corrected=corrected,
                          pair_cost=3*(2*len(group)-totals[1]))
            results[tag] = record
            print(k,tag,totals,"extra",len(extra),"pruned",len(removed),"corrected",corrected)
        stats[k] = results
    save("confirm236.json",encoded(dict(inputs=src,stats=stats)),write)


if __name__=="__main__":
    run(mode())
