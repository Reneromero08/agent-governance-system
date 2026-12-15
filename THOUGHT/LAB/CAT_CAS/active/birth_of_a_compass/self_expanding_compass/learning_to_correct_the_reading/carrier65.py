"""Test a reversible reader edit and decode the weights again on cold start.

FRAME: bridge
CONSTRUCTION INPUTS: inherited transition machine and phase gains, synthetic suffixes, anonymous families and legal triples
VERIFICATION INPUTS: every fault position including the reference, shifted frames, failed menus, work and rollback
CARRIER: catalytic_tape
REPRO: python -B run65.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a policy for correcting the observation that changes the meaning of all the others
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with one adversarial quarter-turn substitution
"""
from functools import lru_cache
import json
import subprocess
import sys
from source65 import HERE,OLD,hashes,parent,fetch,seal,require
from school65 import programs
import memory64
import carrier64
import carrier63 as substrate


def sources():
    return dict(old=OLD,detector=memory64.history(),previous=parent.hashes("carrier64.py",
                "memory64.py","school64.py"),local=hashes("source65.py","school65.py","carrier65.py"))


@lru_cache(None)
def ancestors():
    code,key = carrier64.load()
    d = memory64.load22()
    require(key==OLD and d["alphabet"]==[[0,0],[1,2],[2,0]],"parent")
    return code,d


def train(mode):
    _,d = ancestors()
    out = subprocess.run([sys.executable,"-IB",str(HERE/"school65.py")],
                         input=json.dumps(d["alphabet"]).encode(),capture_output=True)
    require(out.returncode==0,out.stderr[:400])
    lesson = json.loads(out.stdout)
    seal("school65",dict(source=sources(),detector=d,lesson=lesson),mode)
    record,receipt = fetch("school65")
    opcode = record["lesson"]["opcode"]
    require(0<=opcode<len(programs())<=256 and list(programs()[opcode])==lesson["best"],"encoding")
    packet,key = parent.fetch("reader64")
    require(key==OLD,"reader")
    before = packet["raw"]
    cfg = substrate.setup()
    old,paid_old,_ = substrate.check(cfg,before)
    require(list(old)==packet["words"] and old[-1]!=opcode,"change")
    base,a = substrate.install(cfg,before,old[-1],True)
    raw,b = substrate.install(cfg,base,opcode)
    words,paid,count = substrate.check(cfg,raw)
    require(b==count and words[:-1]==old[:-1] and words[-1]==opcode,"installed")
    common,c = substrate.install(cfg,raw,opcode,True)
    after,e = substrate.install(cfg,common,old[-1])
    require(common==base==cfg[0]["snapshot"] and before==after and
            (a,b)==(e,c) and old==substrate.check(cfg,after)[0],"rollback")
    print("updated",old,words,"reads",paid_old,paid,"writes",a,b,c,e,flush=True)
    seal("reader65",dict(parent=key,school=receipt,prior=list(old),words=list(words),
                         raw=raw,edits=[a,b,c,e],reads=[paid_old,paid,paid_old],
                         original=substrate.m.ident(before),state=substrate.m.ident(raw)),mode)


def load():
    code,d = ancestors()
    packet,key = fetch("reader65")
    study,receipt = fetch("school65")
    require(packet["parent"]==OLD and receipt==packet["school"] and
            study["source"]==sources() and study["detector"]==d,"lineage")
    words,paid,n = substrate.check(substrate.setup(),packet["raw"])
    require(list(words)==packet["words"] and n==packet["edits"][1] and
            paid==packet["reads"][1] and substrate.m.ident(packet["raw"])==packet["state"],"cold")
    policy = programs()[words[-1]]
    require(list(policy)==study["lesson"]["best"],"policy")
    return code,policy,key


if __name__=="__main__":
    train(sys.argv[1])
    print(load())
