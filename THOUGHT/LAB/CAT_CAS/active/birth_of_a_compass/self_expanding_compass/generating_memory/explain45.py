"""Probe the single wide rejection after closing the blind study.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter

from link45 import historical, masked_replay, pick, fetch, require
from pair45 import orders, START, LONG
from peer45 import window
from memory45 import packet, read
from crosscheck45 import clean


def report():
    result,_ = fetch("pair_results45")
    (miss,) = [m for m in result["misses"] if m[2]=="wide_compiled"]
    i,name,_,_,info = miss
    require(info["conflict"]==1,"different miss")
    code,rule,*_ = historical()
    seed = START+10*i
    material = window(seed,code,rule,4096)
    _,book = pick(material,dict(orders(seed))[name][LONG-4096:LONG])
    _,trace,_ = masked_replay(book[:416],(16,96,56,1))
    xs = [clean(*row) for row in trace]
    bits = packet(xs)
    rivals = []
    for d in range(1,57):
        for p in (1,-1):
            item = read(bits,d,p,4,1,Counter())
            if item is None:
                continue
            start,a,b,hits = item
            if hits<18:
                continue
            def sign(t):
                q,j = divmod(t-len(xs),d)
                return (((a>>j)&1)-((b>>j)&1))*p**q
            wrong = [t for t,x in enumerate(xs) if x*sign(t)<0]
            blanks = [j for j in range(d) if not sign(len(xs)+j)]
            rivals.append(dict(hits=hits,d=d,p=p,start=start,blanks=blanks,old_conflicts=wrong))
    print(i,name,sorted(rivals,key=lambda r:-r["hits"]))


if __name__=="__main__":
    report()
