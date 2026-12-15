"""Learn a new controller in isolation and install its instructions reversibly.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import subprocess
import sys
from source68 import require,seal,fetch,parent,HERE,OLD,hashes
from fold68 import compile_engine,extension
from play68 import score,new
from worlds68 import tables,draw,signature
from school68 import CODES,ROUNDS
from run67 import lock
import carrier67
import carrier63 as substrate


def sources():
    return dict(parent=OLD,inputs=lock(),deps=parent.hashes("orbit67.py","read67.py"),
                engine=sha256(extension()).hexdigest(),
                here=hashes("source68.py","school68.py","fold68.py","law68.py",
                            "worlds68.py","play68.py","policy68.py","carrier68.py"))


def isolate(file,payload):
    r = subprocess.run([sys.executable,"-IB",str(HERE/file)],capture_output=True,
                       input=json.dumps(payload).encode())
    require(r.returncode==0,r.stderr[:600])
    return json.loads(r.stdout)


@lru_cache(None)
def lineage():
    prior,p,_,token,seen = carrier67.load()
    require(token==OLD,"ancestor")
    engine = (compile_engine(),*prior[1:])
    law = isolate("law68.py",tables())
    return engine,p,law,prior,seen


def evolve(engine,p,law):
    stream = iter(range(1600))
    screens,history,bills = [],[],[]
    seen = set()
    for round_id in range(ROUNDS+1):
        need = 6 if round_id<ROUNDS else 16
        request = isolate("school68.py",history)["request"]
        games = []
        work = Counter()
        r,w = 0,0
        while min(r,w)<need:
            i = next(stream)
            case = draw("fit",i)
            W,D,k,a,_ = case
            u = signature(W,D,k)
            require(u not in seen,"training repeat")
            seen.add(u)
            arena,first,T = new(engine,case,p,law,work)
            label = "other"
            if not first["work"]["ok"] and r<need:
                games.append((arena,first,a,None))
                label,r = "repair",r+1
            elif first["work"]["ok"] and T[1,0]<len(D) and w<need:
                b,proof = arena.convert(a,first,T)
                games.append((arena,first,a,b))
                label,w = "walk",w+1
            screens.append(dict(public=u,i=i,role=label,initial=first["plan"]))
        # Only aggregate rewards go to the optimizing process.
        batch = [dict(id=op,**score(CODES[op],games,3)) for op in request]
        history.append(batch)
        bills.append(dict(work=work,cohort=need))
        print("round",round_id,len(screens),[(x["id"],x["solves"],x["novel"]) for x in batch],
              work["solves"],flush=True)
    study = isolate("school68.py",history)
    return dict(study=study,history=history,screen=screens,bills=bills,law=law)


def train(mode):
    fixed = sources()
    engine,p,law,_,_ = lineage()
    lesson = evolve(engine,p,law)
    require(fixed==sources(),"input drift")
    seal("school68",dict(**lesson,sources=fixed),mode)
    s,receipt = fetch("school68")
    study = s["study"]
    op = study["opcode"]
    require(list(CODES[op])==study["weights"] and 0<=op<256,"opcode")
    print("winner",study,"replies",law,flush=True)
    prior,token = parent.fetch("reader67")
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
    seal("reader68",dict(raw=raw,previous=token,school=receipt,words=list(words),old=list(old),
                         writes=[i,j,k,l],reads=[a,b,c],state=substrate.m.ident(raw),
                         restored=substrate.m.ident(restored)),mode)


def load():
    engine,p,law,prior,seen = lineage()
    image,key = fetch("reader68")
    s,tag = fetch("school68")
    require(s["sources"]==sources() and image["school"]==tag and image["previous"]==OLD and
            law==s["law"] and s["study"]==isolate("school68.py",s["history"]),"lineage")
    words,cost,n = substrate.check(substrate.setup(),image["raw"])
    require(list(words)==image["words"] and n==image["writes"][1] and
            cost==image["reads"][1] and substrate.m.ident(image["raw"])==image["state"],"reopen")
    code = CODES[words[-1]]
    require(list(code)==s["study"]["weights"],"policy")
    return engine,p,law,prior,code,key,seen|{r["public"] for r in s["screen"]}


if __name__=="__main__":
    train(sys.argv[1])
    print(load()[4:6])
