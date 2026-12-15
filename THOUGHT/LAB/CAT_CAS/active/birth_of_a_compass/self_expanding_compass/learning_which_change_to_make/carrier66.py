"""Train the policy separately, install it on the inherited tape and reverse the edit.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from functools import lru_cache
import sys
import json
import subprocess
from source66 import HERE,OLD,parent,require,fetch,seal,hashes
from school66 import programs
import carrier65
import carrier63 as substrate


def sources():
    return dict(prior=OLD,old=parent.hashes("source65.py","carrier65.py","school65.py"),
                here=hashes("school66.py","source66.py","carrier66.py"))


@lru_cache(None)
def lineage():
    measurements,pressure,token = carrier65.load()
    require(token==OLD,"ancestor")
    return measurements,pressure,carrier65.ancestors()[1]["alphabet"]


def train(mode):
    _,_,table = lineage()
    proc = subprocess.run([sys.executable,"-IB",str(HERE/"school66.py")],capture_output=True,
                          input=json.dumps(table).encode())
    require(proc.returncode==0,proc.stderr[:500])
    study = json.loads(proc.stdout)
    seal("school66",dict(sources=sources(),study=study),mode)
    s,receipt = fetch("school66")
    op = s["study"]["opcode"]
    require(0<=op<len(programs())<=256 and list(programs()[op])==study["program"],"slot")
    prior,token = parent.fetch("reader65")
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
    seal("reader66",dict(raw=raw,previous=token,school=receipt,words=list(words),old=list(old),
                         writes=[i,j,k,l],reads=[a,b,c],state=substrate.m.ident(raw),
                         restored=substrate.m.ident(restored)),mode)


def load():
    gains,pressure,T = lineage()
    image,key = fetch("reader66")
    s,tag = fetch("school66")
    require(s["sources"]==sources() and image["school"]==tag and image["previous"]==OLD
            and s["study"]["machine"]==T,"lineage")
    words,cost,n = substrate.check(substrate.setup(),image["raw"])
    require(list(words)==image["words"] and cost==image["reads"][1] and
            n==image["writes"][1] and substrate.m.ident(image["raw"])==image["state"],"reopen")
    policy = programs()[words[-1]]
    require(list(policy)==s["study"]["program"],"decode")
    return gains,pressure,policy,key


if __name__=="__main__":
    train(sys.argv[1])
    print(load())
