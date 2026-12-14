"""Blind transfer of the two programs, with checked links to the Lean statements.

FRAME: calibration
CONSTRUCTION INPUTS: sealed words, anonymized rows and one shifted port
VERIFICATION INPUTS: independent labels, clock tables and live FormalGen verification
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
from collections import Counter
from random import Random
import sys
from sensor import require, observe
from history38 import HERE, pool, channel, make
from rewire import wiring, adapter
from test38 import MODEL, cold
from inherit38 import reopen, ident, seal, source
from unseen import independent
from unfamiliar import circuit, literal, one_round
from allocation38 import NAMES

PIN = "e7902a65398f20c6349b911c09e0fe46d60a882016a17905e89a2648f236a64e"
LOCK = "4c44adac923b78f8cd6864f0464451a80bdad182af493656d681b63ddec825f3"


def expression(word):
    stack = []
    for i in word:
        if i==3:
            b,a = stack.pop(),stack.pop()
            stack.append("(h "+a+" "+b+")")
        else:
            stack.append(("x","y","z")[i])
    require(len(stack)==1, "malformed")
    return stack[0]


def proved(words):
    sys.path.insert(0,str(HERE.parents[4]))
    from FORMALGEN.formalgen.lean_certifier import (
        certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock)
    text = (HERE/"Repair.lean").read_text()
    skeleton, lock = extract_locked_skeleton(text)
    require(lock==LOCK and skeleton.count("<PROOF_SLOT:")==2, "statement changed")
    for k,word in words.items():
        theorem = skeleton.split("theorem "+k+"Repair",1)[1].split(":= by",1)[0]
        require(theorem.strip().endswith(expression(word)+" = add x y"), "wrong expression")
    require(not verify_repair_preserves_lock(skeleton,text.replace("add x y","add y x"))[0],
            "mutation ignored")
    result = certify_lean_source(text,original_locked_source=skeleton)
    require(result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("does not depend on any axioms")==2,
            (result.audit_errors,result.compiler_output[:512]))
    print(result.status, [expression(w) for w in words.values()],flush=True)
    return dict(status=result.status, statements=lock, source=result.certificate_sha256,
                declarations=result.compiler_output.splitlines())


def blinded_products(code,kind,word,base):
    stats = Counter()
    for q in (2,3,6):
        for n in (10,12,14):
            for case in range(8):
                seed = base+10000*q+500*n+case*10
                transcripts = []
                for j in range(2):
                    a = circuit(q,n,bool(j),seed+j)
                    zero = (0,)*n
                    rng = Random(seed+2+j)
                    shift = tuple(rng.randrange(q) for _ in range(n))
                    require(shift!=zero,"no shift")
                    def device(x,y):
                        if kind=="right":
                            x,y = y,x
                        z = tuple((u-v+w)%q for u,v,w in zip(x or zero,y or zero,shift,strict=True))
                        return 0 if z==zero else z
                    handles,raw = channel([tuple(x) for x in a],device,seed+4+j)
                    order = adapter(word,raw)
                    transcripts.append(one_round(handles,order))
                    t = raw.calls
                    got = observe(code,handles,order)
                    price = raw.calls-t
                    original = observe(code,handles,raw)
                    expected = literal(a,q)
                    stats.update(rows=1, errors=int(got!=expected), calls=price,
                                 raw_errors=int(original!=expected))
                require(transcripts[0]==transcripts[1], "one corrected round separates")
    return dict(stats)


def clocks(kind,word):
    checks = 0
    for q in list(range(2,20))+[23,31]:
        for u in range(q):
            def wire(x,y):
                if kind=="right":
                    x,y = y,x
                return (x-y+u)%q
            act = adapter(word, wire)
            for x in range(q):
                for y in range(q):
                    require(act(x,y)==(x+y)%q, "clock law")
                    checks += 1
    return checks


def evaluate(reader,code,kind,word,wrong):
    families = {}
    for k,name in enumerate(NAMES):
        stats = Counter()
        log = []
        for i in range(500,532):
            p = make(name,i)
            rows = pool(p.offers,p.q,reader)
            seed = 8500000+100000*k+1000*i
            for j, row in enumerate(rows):
                x, dev = wiring(row,p.q,kind,seed+j)
                got = observe(code,x,adapter(word,dev))
                price = dev.calls
                old = observe(code,x,dev)
                other = observe(code,x,adapter(wrong,dev))
                true = independent(name,row) is not None
                stats.update(rows=1, positive=int(true), errors=int(got!=true),
                             raw_errors=int(old!=true), wrong_errors=int(other!=true), calls=price)
                log.append((i,j,got,true,old,other,price))
        families[name] = dict(stats=stats, trace=ident(log))
        print(kind,name,dict(stats),flush=True)
    return families


def score(mode, pair=None):
    reader, code = pair or cold()
    data = reopen("adapters.holo", PIN)
    require(data["model"]==MODEL and data["sources"]==source(*data["sources"]), "changed")
    words = {k:data["runs"][k]["selected"] for k in ("left","right")}
    proof = proved(words)
    results = {}
    for kind,other in (("left","right"),("right","left")):
        word = words[kind]
        results[kind] = dict(products=blinded_products(code,kind,word,930000),
                     clock_cells=clocks(kind,word), panels=evaluate(reader,code,kind,word,words[other]))
        print(kind,results[kind]["products"],results[kind]["clock_cells"],flush=True)
    seal("transfer38.holo",mode,dict(adapters=PIN,model=MODEL,proof=proof,results=results,
         sources=source("repair_eval.py","unfamiliar.py","Repair.lean","allocation38.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]), "record or check")
    score(sys.argv[1])
