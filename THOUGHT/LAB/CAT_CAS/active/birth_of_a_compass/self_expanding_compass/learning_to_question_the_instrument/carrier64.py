"""Reprogram the instruction byte on the inherited image and invert the complete operation.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from functools import lru_cache
from itertools import product
import sys
import json
import subprocess
from source64 import OLD,HERE,require,seal,fetch,hashes,parent
import carrier63 as prior
from instrument63 import law
from school64 import mutations


def inputs():
    return dict(src=hashes("source64.py","school64.py","carrier64.py"),
                ancestor=parent.hashes("carrier63.py","instrument63.py","school63.py"),
                parent=OLD)


def instructions(a):
    # Codebook for programs that also reproduce the unrestricted alphabet's
    # 1, m, m^2. Calibration decides between them using unknown settings.
    alphabet = len({sum(x*y for x,y in zip(a,bits))%4 for bits in product(range(2),repeat=3)})
    return [[mix,[r,t]] for r,t in product(range(-9,10),repeat=2)
            if r*alphabet+t==alphabet**2 for mix in [a]+mutations(a)]


def read_ancestor():
    words,key = prior.load()
    require(key==OLD,"wrong parent")
    mix,schedule = law(words[-1])
    require(schedule[0]!=0 and not any(schedule[1:]),"reference schedule")
    return words,[list(mix),schedule[0]]


def school(mode):
    words,p = read_ancestor()
    s = subprocess.run([sys.executable,"-IB",str(HERE/"school64.py")],
                       input=json.dumps(p).encode(),capture_output=True)
    require(s.returncode==0,s.stderr[:500])
    lesson = json.loads(s.stdout)
    opcode = instructions(p[0]).index([lesson["proposal"]["edit"],lesson["capacity"]["coeff"]])
    require(0<=opcode<256 and lesson["ancestor"]==p,"instruction overflow")
    print("instruction",opcode,"gain",lesson["proposal"]["edit"],
          "recurrence",lesson["capacity"],flush=True)
    seal("school64",dict(lesson=lesson,sources=inputs(),opcode=opcode),mode)


def mount():
    s,lesson = fetch("school64")
    require(s["sources"]==inputs(),"drift")
    prior_words,_ = read_ancestor()
    ancestor,key = parent.fetch("reader63")
    require(key==OLD,"wrong parent")
    before = ancestor["writer"]["snapshot"]
    cfg = prior.setup()
    base,n = prior.install(cfg,before,prior_words[-1],True)
    require(base==cfg[0]["snapshot"],"inversion")
    raw,m = prior.install(cfg,base,s["opcode"])
    words,paid,changes = prior.check(cfg,raw)
    require(words[:-1]==prior_words[:-1] and words[-1]==s["opcode"] and m==changes,
            "wrong read")
    # Compare all protected readings before, during and after.
    require(prior.check(cfg,before)[0]==prior_words,"retention")
    first,k = prior.install(cfg,raw,words[-1],True)
    back,z = prior.install(cfg,first,prior_words[-1])
    require(first==base and back==before and k==m and z==n,"rollback")
    restored,p,_ = prior.check(cfg,back)
    require(restored==prior_words,"restored reader")
    print("mount",list(map(hex,words)),n,m,paid,"restore",p,flush=True)
    return dict(raw=raw,words=list(words),parent=OLD,receipt=lesson,
                writes_forward=[n,m],writes_reverse=[k,z],reads=paid,restored_reads=p,
                original=prior.m.ident(before),state=prior.m.ident(raw))


def train(mode):
    school(mode)
    seal("reader64",mount(),mode)


@lru_cache(None)
def load():
    packet,key = fetch("reader64")
    s,receipt = fetch("school64")
    require(s["sources"]==inputs() and receipt==packet["receipt"] and
            packet["parent"]==OLD,"lineage")
    words,p = read_ancestor()
    actual,paid,n = prior.check(prior.setup(),packet["raw"])
    require(list(actual)==packet["words"] and actual[:-1]==words[:-1] and
            actual[-1]==s["opcode"] and n==packet["writes_forward"][1] and
            prior.m.ident(packet["raw"])==packet["state"] and paid==packet["reads"],"cold")
    a,b = p
    edit,rule = instructions(a)[actual[-1]]
    lesson = s["lesson"]
    require([edit,rule]==[lesson["proposal"]["edit"],lesson["capacity"]["coeff"]],"decode")
    return dict(base=a,pulse=b,edit=edit,rule=rule,flip=lesson["flip"],
                symbols=lesson["symbols"]["1"],seeds=lesson["capacity"]["history"][:2]),key


if __name__=="__main__":
    train(sys.argv[1])
    print(load())
