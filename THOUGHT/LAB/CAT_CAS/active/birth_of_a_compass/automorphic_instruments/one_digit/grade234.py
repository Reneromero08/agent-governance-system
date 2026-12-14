"""Score calibration, individual identities and independent transfer only after sealing decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
"""

import json
from hashlib import sha256
from collections import Counter
from flint import arb,ctx

from grade233 import local,grade_sign
from peel227 import HERE,encoded,mode,need,digest,lock,save

REG = "b800b5416bac52c446eeb7a6186c66758c05b698"
T = 10**12
SIZES = (3,4,8,16,32,48,50)
REPS = 12
METHODS = ("top","requested","collective","oracle","unsafe")
SRC = ("panel234.json","blind234.json","bound234.json","UNLABELED_PLAN234.md","blind234.py",
       "bound234.py","panel234.py","grade233.py","grade233.json","correlate233.json",
       "blind233.json","instrument233.json","grade230.py","peel227.py")


def h(tag,j):
    return sha256(bytes.fromhex(REG)+tag.encode()+j.to_bytes(4,"big")).hexdigest()


def order(tag,n):
    return sorted(range(n),key=lambda j:h(tag,j))


def truths(j):
    return local(772+4*j,arb(1+int(h("frequency",j)[:4],16)%4096)/32)["gaps"]


def rho(gaps):
    # Endpoints of sorted coordinates sort independently. Each doubled
    # rank midpoint hence lies between the two corresponding sums.
    u,v = map(sorted,zip(*gaps,strict=True))
    lo = hi = 0
    for i in range(len(gaps)):
        x,y = u[i]+u[-1-i],v[i]+v[-1-i]
        lo = max(lo,x,-y)
        hi = max(hi,y,-x)
    return [lo//2,(hi+1)//2]


def identities(tag,n,arms):
    a,b = order(tag+".a",n),order(tag+".b",n)
    def same(pair):
        return a[pair[0]]==b[pair[1]] if pair else None
    return [[same(r["ids"]),same(r["unsafe_ids"])] for r in arms]


def old_grades(pred,grade,prev):
    archive = grade["refs"]["fresh"]
    truth = [z["gaps"][0] for z in archive]
    signs = []
    for z,row in zip(archive,prev["groups"]["fresh"],strict=True):
        for j,r in enumerate(row["bob"][1]["raw"]):
            signs.append((r[1],z["gaps"][j%4]))
    need(len(signs)==384 and sum(u!=0 for u,p in signs)==305,"Previous signs")
    def evaluate(s):
        return dict(Counter(grade_sign(s*u,*p) for u,p in signs))
    result = []
    for twin,d in enumerate(pred["old"]):
        pool = truth+[[-y,-x] for x,y in truth] if twin else truth
        n = len(pool)
        a,b = order("old.a",n),order("old.b",n)
        def far(row,ids):
            return max(max(z-pool[j][0],pool[j][1]-z) for z,j in zip(row,ids,strict=True))
        marks = identities("old",n,d["arms"])
        arm = d["arms"][1]
        i,j = arm["unsafe_ids"]
        r = dict(n=n,rho=rho(pool),price=d["t"],peak=[far(d["x"],a),far(d["y"],b)],
                 matches=marks,unsafe_original=[a[i],b[j]],
                 reversed={name:evaluate(arm[name]) for name in METHODS})
        print("Archive",n,marks,arm,r["reversed"],flush=True)
        result.append(r)
    return result


def classify(name,panels,ref,bounds):
    out = {}
    for key,d in bounds["designs"].items():
        s = d["promise"]*10**6
        t = sum(v["ceiling"] for v in d["readers"])*10**6
        summary = {}
        for trial in ("clean","stress"):
            counts = Counter()
            stats = {k:Counter() for k in METHODS}
            for (i,p),gaps in zip(panels,ref,strict=True):
                lo,hi = rho(gaps)
                arms = p[key][trial]
                ids = identities("group."+str(i),len(gaps),arms)
                counts["promised"] += int(lo>=s)
                counts["open_promise"] += int(lo<s<=hi)
                counts["sufficient"] += int(lo>d["cost"]*10**6)
                counts["above_joint"] += int(lo>t)
                counts["total"] += 1
                counts["isolated"] += arms[0]["count"]
                for method,u in stats.items():
                    ans = [a[method] for a in arms]
                    fail = (ans[0]==-1 or ans[1]==1)
                    decided = ans==[1,-1]
                    u["wrong"] += int(fail)
                    u["both"] += int(decided)
                    u["partial"] += int(not fail and not decided and any(ans))
                    u["neither"] += int(not any(ans))
                    u["miss_promise"] += int(lo>=s and not decided)
                    if method=="oracle":
                        u["miss_joint"] += int(lo>t and not decided)
                    if method=="collective":
                        u["miss_bound"] += int(lo>d["cost"]*10**6 and not decided)
                counts["bad_pair"] += int(any(r[0] is False for r in ids))
                counts["same_unsafe"] += int(all(r[1] is True for r in ids))
            summary[trial] = dict(counts=counts,methods=stats)
            print(name,key,trial,counts["promised"],[(v["both"],v["wrong"]) for v in stats.values()])
        out[key] = summary
    return out


def transferred(pred,ref,filters):
    # Score the two possible fixed multipliers once on the new predictions.
    # Refusal multiplies by zero, so it suppresses every ordered answer.
    out = {}
    for name,targets in ref.items():
        both = pred["transfer"][name]
        result = []
        for j,f in enumerate(filters):
            decisions = {k:Counter() for k in ("clean","robust","stale")}
            peak = 0
            for i,hid in enumerate(order(name,len(targets))):
                q = targets[hid][j+1]
                raw,rev = (row[i][j] for row in both)
                need(raw==[-v for v in rev],"Reversed signs")
                peak = max(peak,q[1]-raw[0],raw[0]-q[0])
                for k,v in zip(decisions,(-rev[1],-rev[2],rev[1]),strict=True):
                    decisions[k][grade_sign(v,*q)] += 1
            result.append(dict(peak=peak,bound=f["bounds"]["radius"],scores=decisions))
        out[name] = result
        print(name,[d["scores"]["clean"] for d in result])
    return out


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest(lock(f)) for f in SRC}
    src["grade234.py"] = digest((HERE/"grade234.py").read_bytes())
    p,b,d = [json.loads(lock(k)) for k in SRC[:3]]
    need(p["seed"]==REG and b["inputs"]["panel234.json"]==src["panel234.json"],"Seal")
    grade = json.loads(lock("grade233.json"))
    prev = json.loads(lock("blind233.json"))
    even = json.loads(lock("correlate233.json"))
    old = old_grades(b,grade,prev)
    groups = list(enumerate(b["groups"]))
    out = {}
    cursor = offset = 0
    refs = []
    for n in SIZES:
        target = []
        for j in range(REPS):
            target.append([truths(i)[0] for i in range(offset,offset+n)])
            offset += n
        out[str(n)] = classify(n,groups[cursor:cursor+REPS],target,d)
        refs.extend(target)
        cursor += REPS
    both = [[v["gaps"] for v in even["refs"][key]] for key in ("primary","conjugate")]
    pic = [[both[(code>>j)&1][j][0] for j in range(6)] for code in range(64)]
    full = [[row[0] for pair in zip(*both,strict=True) for row in pair]]
    need(len(groups)==cursor+65,"Catalogue count")
    out["wave"] = classify("wave",groups[cursor:-1],pic,d)
    out["mirror"] = classify("mirror",groups[-1:],full,d)
    refs.extend(pic+full)
    query = dict(fresh=[truths(offset+j) for j in range(48)],
                 picard=[row for pair in zip(*both,strict=True) for row in pair])
    filters = json.loads(lock("instrument233.json"))["bob"][5:]
    transfer = transferred(b,query,filters)
    save("grade234.json",encoded(dict(inputs=src,ticks=T,old=old,fresh_count=offset,
         references=refs,transfer_refs=query,transfer=transfer,results=out)),write)


if __name__=="__main__":
    run(mode())
