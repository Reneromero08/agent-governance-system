"""Freeze decisions and abstentions for the old and new object languages before any exact readout.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
from random import Random
import sys

from access import ROOT,digest,ident,open_record,old,reopen,save,transition,envelope
from objects import check,insert,represent,search,symbols
from learn import inspect,decode
from populations import batch,transfer

KIND = "compass.directed_families.v1"


def pack_flags(g,view,mask,assignment):
    flags = decode(symbols(view,assignment),mask)
    reason,where = inspect(g,flags)
    return [reason,where,hex(sum(bit<<i for i,bit in enumerate(flags)))]


def offer(g,programs,codes,seed):
    (i,old_mask),(j,mask) = programs
    left = represent(g,i)
    right = represent(g,j)
    short,full = codes
    rows = right[0]
    earlier,a,_ = search(left[0],full)
    smaller,b,_ = search(rows,short)
    current,c,paths = search(rows,full)

    def read(picks):
        return pack_flags(g,right,mask,picks)

    order = list(range(len(rows)))
    base = read(insert(rows,order))
    scarce = read(insert(rows,sorted(order,key=lambda k:len(rows[k]))))
    rng = Random(seed)
    best = base
    for _ in range(c):
        rng.shuffle(order)
        attempt = read(insert(rows,order))
        if best[0]!="closed":
            best = attempt
    return dict(arms=dict(earlier=pack_flags(g,left,old_mask,earlier),short=read(smaller),
                          current=read(current),initial=base,fewest=scarce,restarts=best),
                cost=dict(earlier_jobs=len(left[0]),jobs=len(rows),earlier_slots=left[3],
                          slots=right[3],earlier_pairs=sum(map(len,left[0])),pairs=sum(map(len,rows)),
                          earlier_attempts=a+1,short_attempts=b+1,attempts=c+1,hops=sum(paths)))


def evidence(body):
    return envelope(KIND,body,[transition({},body,"condition_on_the_proposal",0)],
                    "intersect all residual implications with future restrictions or abstain")


def main(mode,pin,first):
    check(mode in ("check","record"),"Unknown command")
    weights,programs,view = reopen(1,pin)
    earlier,prior,earlier_view = reopen(0,first)
    check(len(programs)==2 and prior==programs[:1] and earlier_view==view and
          old.decode(earlier)==old.decode(weights),"Retention")
    codes = old.decode(weights)
    retained = [offer(g,programs,codes,4709+i) for i,g in enumerate(batch(0)+batch(1))]
    check(all(x["arms"]["current"][0]=="closed" for x in retained),"Lost a learned case")
    records = []
    for i,(kind,g) in enumerate(transfer()):
        check(g[0]>6,"Training overlap")
        records.append(dict(kind=kind,graph=ident(g),**offer(g,programs,codes,972003+i)))
    body = dict(parent=pin,earlier=first,view=view,programs=programs,search=codes,
                retention=ident(retained),records=records,planner=digest((ROOT/"exercise.py").read_bytes()))
    raw = evidence(body)
    check(open_record(raw,digest(raw),KIND)==body,"Corrupt packet")
    save("offers.holo",raw,mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
