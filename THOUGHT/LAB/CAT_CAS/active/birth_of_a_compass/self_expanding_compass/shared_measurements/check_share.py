"""Recheck each affine alternative, all small masks, cold transfer and prior tasks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
"""
from functools import reduce
from itertools import combinations
from operator import xor
from random import Random
import numpy as np

from share_base import (FAMILIES,PIN,PLACE,SOLUTIONS,check,cli,digest,hashes,ident,
                        load,open_record,pack,recall,reopen,save,unpack)
from fibers import batch,edge,values
from affine import requests
from fit_share import SUPPORTS,exhaustive,predict,recover


def possible(fibers,pins):
    # Independent column elimination on the conditions for two contexts
    # whose possible readouts are disjoint. No search over learned clauses.
    if len(fibers)==2:
        return True
    for (a,v),(b,w) in combinations(fibers,2):
        matrix = [(x,0) for x in v+w]+[(a^b,1)]+[(t>>1,t%2) for t in pins]
        while True:
            use = next((x & -x for x,y in matrix if x),0)
            if not use:
                break
            u,rhs = next((x,y) for x,y in matrix if x & use)
            matrix = [(x^u,y^rhs) if x & use else (x,y) for x,y in matrix]
        if not any(y for x,y in matrix):
            return True
    return False


def read(mask,x):
    return sum((x>>k)&1 for k in range(mask.bit_length()) if (mask>>k)&1)%2


def signature(fibers,m):
    result = []
    for a,basis in fibers:
        outcome = read(m,a)
        result.append(2 if any(read(m,a^v)!=outcome for v in basis) else outcome)
    return tuple(result)


def legal(m,pins):
    return all(read(p>>1,m)==p%2 for p in pins)


def verify_certificate(f,part,pins):
    m,proofs = part["mask"],part["proofs"]
    count = len(f["systems"])
    if f["stop"] is not None:
        check(m==0 and not proofs and part["code"]==[f["stop"]]*2,"Unnecessary observation")
        return
    check(len(proofs)<=count, "Extra proof")
    for proof, system in zip(proofs,f["systems"]):
        rows = system+pins
        check(0<proof<1<<len(rows) and reduce(xor,(q for i,q in enumerate(rows) if proof>>i&1),0)==1,
              "Invalid contradiction")
    if m is None:
        check(part["code"] is None and len(proofs)==count,"Missing negative proof")
    else:
        check(len(proofs)<count and 0<m<1<<f["width"] and
              legal(m,f["systems"][len(proofs)]+pins),"False feasible mask")


def measure(x,mask,loan):
    before = digest(bytes([loan]))
    meter,cell = 0,loan
    wires = [i for i in range(mask.bit_length()) if (mask>>i)&1]
    for turn in range(2):
        meter ^= cell
        for j in wires:
            cell ^= x>>j&1
        meter ^= cell
        for j in reversed(wires):
            cell ^= x>>j&1
        if turn==0:
            bit = meter
    check(not meter and digest(bytes([cell]))==before and cell==loan,"Tape drift")
    return bit


def apply(fibers,part,seed):
    m,code = part["mask"],part["code"]
    if m is None:
        return 0,None
    check(len(code)==2 and all(len(row)==3 and set(row)<={0,1} for row in code),"Wrong capacity")
    rng = Random(seed)
    records = []
    for i,(a,directions) in enumerate(fibers):
        # Center and single increments realize every possible bit.
        xs = [a]+[a^d for d in directions]+[a^reduce(xor,(d for d in directions if rng.getrandbits(1)),0)
                                            for _ in range(3)]
        for x in xs:
            for local in edge(i):
                loan = rng.getrandbits(1)
                sensed = measure(x,m,loan) if m else 0
                answer = code[sensed][local]
                message = measure(answer,1,loan)
                received = read(m,x)
                match = [y for y in edge(i) if code[received][y]==message]
                check(sensed==received and match==[local],"False handoff")
                records.append([x,sensed,local,message,loan])
    return len(records),ident(records)


def inspect(world,family,index,response,family_pin,cold):
    n,fibers = world["width"],world["fibers"]
    check(ident(world)==family["device"] and len(response["singles"])==n,"Mismatched case")
    easy = len(fibers)==2
    units = []
    for bit, violations in enumerate(response["singles"]):
        mask = 1 << bit
        check(len(violations)==len(family["systems"]),"Missing tap")
        for ix,system in zip(violations,family["systems"],strict=True):
            check((ix==-1 and legal(mask,system)) or
                  (0<=ix<len(system) and not legal(mask,[system[ix]])), "Invalid tap certificate")
        if not easy:
            check((-1 in violations)==exhaustive(signature(fibers,mask)),"Single tap drift")
        if -1 in violations:
            units.append(mask)
    if n==8 and not easy:
        domains = [values(f) for f in fibers]
        for m in range(1,256):
            images = [{read(m,x) for x in xs} for xs in domains]
            sig = tuple(2 if len(t)>1 else next(iter(t)) for t in images)
            check(sig==signature(fibers,m) and
                  exhaustive(sig)==any(legal(m,s) for s in family["systems"]),"Enumeration failed")
    trials = []
    for stage,((pins,guess),part) in enumerate(zip(requests(family_pin,index,n),
                                                    response["replies"],strict=True)):
        verify_certificate(family,part,pins)
        good = part["mask"] is not None
        check(good==possible(fibers,pins),"Independent feasibility mismatch")
        count,receipt = apply(fibers,part,ident([cold,index,stage]))
        width = (part["mask"] or 0).bit_count()
        trials.append(dict(success=good, stopped=easy, single=easy or any(legal(u,pins) for u in units),
                           random=easy or bool(guess and exhaustive(signature(fibers,guess))),
                           cost=part["cost"], proofs=len(part["proofs"]), taps=width,
                           transfers=count, receipt=receipt, operations=4*count*(1+width)))
    return trials

def history(reader):
    from inquiry_trial import install
    from audit_inquiry import old_results
    from inquiry_base import checked
    from meter_inquiry import committed
    from encode_sender import exercise
    from transfer_base import HERE,KIND,ARMS,tasks
    from learning_to_inquire.run import BLIND
    from outside_handoff.run import SEAL
    prior,old = reopen(reader["parent"].encode(),PIN)
    core = dict(prior,weights=reader["weights"])
    codes = recall(core["source"].encode(),core["weights"],core["events"])
    check(old==codes,"Old instructions drift")
    before = checked("blind.json",BLIND)
    for i,row in enumerate(before["rounds"],1):
        check(ident(install(i,core,codes))==ident(committed(row)),"Old tree changed")
    outside = open_record((HERE/"senders.holo").read_bytes(),SEAL,KIND)
    bank = {k:unpack(code)[0] for k,code in zip(ARMS,codes,strict=True)}
    check(ident(bank)==outside["policies"],"Wrong outside policies")
    for j,(name,rows) in enumerate(tasks()[1]):
        check(exercise(j,name,rows,bank)==outside["discoveries"][name],"Outside policy changed")
    return dict(earlier=old_results(core), trees=384, controls=144, outside=15)


def summary(records,n):
    regular = [r["cases"] for r in records if r["kind"]=="regular" and r["width"]==n]
    controls = [r for r in records if r["kind"]!="regular" and r["width"]==n]
    check(len(regular)==64 and len(controls)==16, "Wrong sample")
    for rec in controls:
        for trial in rec["cases"]:
            check((rec["kind"]=="easy")==trial["success"]==trial["stopped"],"Control failed")
    advantages = [int(row[1]["success"])-int(row[1]["stopped"]) for row in regular]
    stats = np.random.default_rng(791000+n).choice(advantages,(10000,64)).mean(axis=1)
    interval = np.quantile(stats,[.025,.975]).tolist()
    totals = [{k:sum(r[j][k] for r in regular) for k in regular[0][j] if k!="receipt"} for j in range(4)]
    gain = sum(advantages)/64
    print(n,[q["success"] for q in totals],"two pins",totals[1],"CI",interval,flush=True)
    return dict(totals=totals,gain=gain,ci=interval,passed=gain>=.25 and interval[0]>0)


def run(write,fp,ap):
    families = load("families.holo",FAMILIES,fp)
    answers = load("instruments.holo",SOLUTIONS,ap)
    obj,program,_ = recover(families["parent"])
    check(answers["parent"]==fp and ident(program)==families["program"] and
          all(predict(program,q)==exhaustive(q) for q in SUPPORTS),"Broken handoff")
    records = []
    for i,((kind,w),f,item) in enumerate(zip(batch(),families["families"],answers["answers"],strict=True)):
        cases = inspect(w,f,i,item,fp,ap)
        records.append(dict(kind=kind,width=w["width"],cases=cases,bytes=len(pack(f)),
                            construction_rows=sum(map(len,f["systems"])),answer_bytes=len(pack(item))))
    result = {str(n):summary(records,n) for n in (8,16,24,40,64)}
    data = dict(hashes=hashes("shared.holo","families.holo","instruments.holo","check_share.py",
                              "../outside_handoff/senders.holo","../learning_to_inquire/blind.json"),
                summary=result,verified=all(x["passed"] for x in result.values()),
                retained=history(obj), records=records)
    print("Verified",data["verified"],flush=True)
    save("scores.json",data,write)


if __name__=="__main__":
    run(*cli(2))
