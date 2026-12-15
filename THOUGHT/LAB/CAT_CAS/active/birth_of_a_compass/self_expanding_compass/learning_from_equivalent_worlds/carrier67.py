"""Rebuild blind lessons, select a code from experience and reversibly install it.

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
from functools import lru_cache
import json
import subprocess
import sys
from source67 import HERE,OLD,parent,require,fetch,seal,hashes,digest
from school67 import POLICIES,CODES,MAPS
from exchange67 import verify_map
from worlds67 import world,signature
from contest67 import take,move,blind_retry
from search67 import Job,compile_engine,extension
from replay65 import alphabet
from run66 import files
from hashlib import sha256
import carrier66
import carrier63 as substrate


def sources():
    return dict(prior=OLD,old=files(),hooks=parent.hashes("origin66.py","exchange66.py"),
                compiled_source=sha256(extension()).hexdigest(),
                here=hashes("source67.py","carrier67.py","worlds67.py","school67.py",
                            "exchange67.py","rank67.py","contest67.py","search67.py"))


def isolate(data):
    r = subprocess.run([sys.executable,"-IB",str(HERE/"school67.py")],capture_output=True,
                       input=json.dumps(data).encode())
    require(r.returncode==0,r.stderr[:500])
    return json.loads(r.stdout)


@lru_cache(None)
def lineage():
    code,rank,law,token = carrier66.load()
    require(token==OLD,"parent")
    lut,physical = alphabet()
    return (compile_engine(),code,rank,law,lut),physical


def collect(engine,p):
    seen,rows,bank = set(),[],{}
    for stream,key in (("source","mirror"),("ordinary","ordinary")):
        work = Counter()
        pool = []
        # First five infrastructure probes are never candidates.
        for i in range(100,460):
            W,D,k,a,cost = world(stream,i)
            u = signature(W,D,k)
            require(u not in seen,"duplicate")
            seen.add(u)
            job = Job(engine,W,D,k)
            parent,T = take(work,job,a)
            row = dict(i=i,public=u,ref=a,root=parent["plan"],ok=parent["work"]["ok"],
                       visits=parent["work"]["visits"],construction=cost)
            if stream=="source" and row["ok"] and T[1,0]<job.n:
                b,conversion = move(work,job,a,T,p,parent["events"])
                target,_ = take(work,job,b)
                row.update(exchange=conversion["converted"],reference=b,target=target["plan"],
                           solved=target["work"]["ok"],second_visits=target["work"]["visits"])
                if not row["solved"]:
                    pool.append((i,b))
            if stream=="ordinary" and not row["ok"]:
                pool.append((i,a))
            rows.append(row)
        bank[key] = dict(available=len(pool),ids=pool[:32],screen=work)
        print("screen",stream,len(pool),work["solves"],work["visits"],flush=True)
    count = min(len(b["ids"]) for b in bank.values())
    require(count>0,"no lessons")
    data = {}
    for arm,b in bank.items():
        totals = Counter()
        work = []
        data[arm] = []
        b["ids"] = b["ids"][:count]
        stream = "source" if arm=="mirror" else "ordinary"
        for i,a in b["ids"]:
            W,D,k,_,_ = world(stream,i)
            job = Job(engine,W,D,k)
            first,_ = take(totals,job,a)
            require(not first["work"]["ok"],"unsolved")
            retry,_ = blind_retry(job,a,first,totals)
            work.append(dict(first=first["plan"],retries=digest(retry)))
            data[arm].append([retry["arms"][str(h)]["score"] for h in range(len(POLICIES))])
        b.update(receipts=work,cost=totals)
        print("lessons",arm,count,totals["solves"],totals["visits"],flush=True)
    return data,bank,rows


def train(mode):
    lock = sources()
    engine,physical = lineage()
    fit = isolate({})
    p = MAPS[fit["index"]]
    verify = verify_map(p)
    data,bank,screen = collect(engine,p)
    study = isolate(data)
    require(study["index"]==fit["index"] and sources()==lock,"drift")
    for name,arm in study["arms"].items():
        print(name,arm["arm"],arm["weights"],arm["stats"][arm["arm"]],flush=True)
    seal("school67",dict(study=study,sources=lock,physical=physical,verify=verify,
                         data=data,bank=bank,screen=screen),mode)
    s,receipt = fetch("school67")
    op = s["study"]["opcode"]
    require(CODES[op]==(fit["index"],study["arms"]["mirror"]["arm"]) and 0<=op<256,"slot")
    prior,token = parent.fetch("reader66")
    require(token==OLD,"source image")
    before = prior["raw"]
    cfg = substrate.setup()
    old,a,_ = substrate.check(cfg,before)
    first,i = substrate.install(cfg,before,old[-1],True)
    raw,j = substrate.install(cfg,first,op)
    words,b,n = substrate.check(cfg,raw)
    require(list(old)==prior["words"] and old[-1]!=op and words[:-1]==old[:-1] and
            words[-1]==op and n==j,"retention")
    undo,k = substrate.install(cfg,raw,op,True)
    restored,l = substrate.install(cfg,undo,old[-1])
    unchanged,c,_ = substrate.check(cfg,restored)
    require(first==undo==cfg[0]["snapshot"] and i==l and j==k and
            restored==before and unchanged==old and a==c,"rollback")
    print("edit",old,words,"reads",a,b,c,"writes",i,j,k,l,flush=True)
    seal("reader67",dict(raw=raw,previous=token,school=receipt,words=list(words),old=list(old),
                         writes=[i,j,k,l],reads=[a,b,c],state=substrate.m.ident(raw),
                         restored=substrate.m.ident(restored)),mode)


def load():
    engine,physical = lineage()
    image,key = fetch("reader67")
    s,receipt = fetch("school67")
    require(s["sources"]==sources() and image["school"]==receipt and image["previous"]==OLD
            and s["physical"]==physical and isolate(s["data"])==s["study"],"lineage")
    words,cost,n = substrate.check(substrate.setup(),image["raw"])
    require(list(words)==image["words"] and cost==image["reads"][1] and
            n==image["writes"][1] and substrate.m.ident(image["raw"])==image["state"],"reopen")
    j,h = CODES[words[-1]]
    learned = s["study"]
    require(j==learned["index"] and h==learned["arms"]["mirror"]["arm"],"decode")
    learned["arms"]["mirror"]["arm"] = h
    return engine,MAPS[j],learned,key,{r["public"] for r in s["screen"]}


if __name__=="__main__":
    train(sys.argv[1])
    print(load()[3])
