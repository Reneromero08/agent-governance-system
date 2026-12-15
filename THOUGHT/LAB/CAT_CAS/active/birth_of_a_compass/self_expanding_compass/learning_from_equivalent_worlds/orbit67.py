"""Follow phase exchanges until the deterministic anchored search closes or stops.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter
import sys
from source67 import digest,require,fetch,seal,hashes
from search67 import Job
from carrier67 import load
from school67 import POLICIES
from rank67 import hist,rank,exclude,SIZE
from exchange67 import swap
from worlds67 import panel,signature
from run67 import lock,KEY
from contest67 import take,move
from read67 import pairs

MAIN = "f48c7c267404f39896e8a134e96814ff70942be2b2d348acdf3a4f7d884b0457"


def tree_id(T):
    def walk(i):
        if i<=0:
            return i
        return [int(T[i,0]),*[walk(int(c)) for c in T[i,1:]]]
    return digest(walk(1))


def dispatch(job,a,first,cost):
    # Use the deployed rule only. No access to the previous move,
    # transformed policy, panel, other controls or incoming edge.
    def shortlist(b):
        cost.update(ranks=1,rank_labels=job.m*job.n*2)
        values = (job.raw-job.raw[:,b:b+1])%4
        return rank(hist(values),b,job.m,job.n,job.k-1)
    order = shortlist(a)
    require(first["tried"]==order[:len(first["tried"])],"order drift")
    menu = [b for b in order if b not in exclude(first)][:SIZE]
    def score(b):
        return shortlist(b).index(a) if b<job.n else 2*job.n
    return sorted(menu,key=score)[:3]


def vertex(job,a,cost,p):
    first,T = take(cost,job,a)
    point = dict(a=a,first=first["plan"],failed=1-first["work"]["ok"])
    actual = first
    if point["failed"]:
        seq = dispatch(job,a,first,cost)
        if seq:
            actual,T = take(cost,job,a,seq)
            point.update(seq=seq,retry=actual["plan"])
    point["ok"] = actual["work"]["ok"]
    if point["ok"]:
        point["tree"] = tree_id(T)
        if T[1,0]<job.n:
            b,conversion = move(cost,job,a,T,p,actual["events"])
            _,U = swap(a,T,job.n,p)
            cost.update(audit_nodes=len(T)-1)
            point.update(b=b,conversion=conversion["converted"],translated=tree_id(U))
    return point


def existing(v,r):
    require(v["first"]==r["first"]["plan"] and v["a"]==r["anchor"],"first trace")
    if v["failed"]:
        retry = r["retry"]
        arm = retry["arms"]["mirror"]
        i = arm["index"]
        require(v["ok"]==arm["score"][0],"status")
        if i>=0:
            item = retry["attempts"][i]
            require(item["seq"]==v["seq"] and v["retry"]==item["plan"],"policy drift")
        else:
            require("seq" not in v,"nonempty")
        if "child" in retry:
            require(v["b"]==retry["child"]["ref"] and
                    v["conversion"]==retry["child"]["swap"]["converted"],"child")


def follow(job,a,cost,p,prior):
    path = []
    seen = {}
    loop = None
    while a not in seen:
        require(len(path)<job.n,"unbounded")
        v = vertex(job,a,cost,p)
        seen[a] = len(path)
        path.append(v)
        if "b" not in v:
            end = "gain" if v["ok"] else "failure"
            break
        a = v["b"]
    else:
        end,loop = "cycle",seen[a]
    existing(path[0],prior)
    if "exchange" in prior:
        require(path[0]["conversion"]==prior["exchange"]["transfer"]["converted"],"transfer")
        existing(path[1],prior["exchange"])
    for i,row in enumerate((prior,prior.get("exchange",{}))):
        if "child" in row.get("retry",{}):
            c = row["retry"]["child"]
            require(path[seen[c["ref"]]]["first"]==c["parent"]["plan"],"descendant")
    for v in path:
        if "b" in v:
            target = path[seen[v["b"]]]
            v["same"] = int(v["translated"]==target.get("tree"))
    return dict(path=path,end=end,preperiod=loop,period=len(path)-loop if loop is not None else 0)


def opportunities(rows):
    opportunities = Counter()
    for row in rows:
        if "retry" in row:
            wins = {h for h,y in pairs(row["retry"]) if y[0]}
            opportunities.update(failures=1,any=int(bool(wins)),random=int(any(h.startswith("random") for h in wins)),
                                 just_random=int(bool(wins) and all(h.startswith("random") for h in wins)),
                                 either=int(bool({"mirror","forward"}&wins)),
                                 both=int({"mirror","forward"}<=wins))
    return opportunities


def run(mode):
    source,key = fetch("results67")
    require(key==MAIN and source["sources"]==lock(),"source")
    engine,p,study,tag,_ = load()
    require(tag==KEY and POLICIES[study["arms"]["mirror"]["arm"]]==(0,1,0,0,0),"image")
    costs = Counter()
    records = []
    for prior,case in zip(source["rows"],panel(),strict=True):
        name,i,(W,D,k,a,_) = case
        require((name,i,signature(W,D,k))==(prior["domain"],prior["i"],prior["public"]),"game")
        result = follow(Job(engine,W,D,k),a,costs,p,prior)
        records.append(dict(name=name,i=i,**result))
    possible = opportunities(source["rows"])
    for label,test in (("all",lambda p:True),
                       ("repairs",lambda p:p[0]["failed"] and p[0]["ok"]),
                       ("fourteen",lambda p:p[0]["failed"] and len(p)>1 and p[1]["failed"])):
        pool = [r for r in records if test(r["path"])]
        counts = Counter((r["end"],r["preperiod"],r["period"]) for r in pool)
        print(label,len(pool),counts,flush=True)
    print(possible,costs,flush=True)
    seal("orbit67",dict(source=hashes("orbit67.py","orbit.md","read67.py"),study=key,
                        choices=possible,work=costs,rows=records),mode)


if __name__=="__main__":
    run(sys.argv[1])
