"""Prepare unlabeled tap restrictions, preserve every obtainable distinction and rehearse refusals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, let the reader construct a stable measurement from imperfect access and its own counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear measurement families, synthetic development and classical simulator transfer
"""
from random import Random
import zlib
from spaces import read,check,Span,indices


def banks(i,n,D):
    wire = [1<<k for k in range(n)]
    rng = Random(4230551+i)
    mixed = wire.copy()
    for _ in range(3):
        rng.shuffle(mixed)
        for j in range(0,n-1,2):
            mixed[j] ^= mixed[j+1]
    rng.shuffle(mixed)
    check(len(Span(mixed).pivots)==n,"Lost information in the mixing control")
    return dict(wire=wire,mixed=mixed,partial=mixed[:n//2],detectors=D)


def store(rows,n):
    return zlib.compress(b"".join(v.to_bytes((n+7)//8,"little") for v in rows),9).hex()


def unpack(text,n):
    width = (n+7)//8
    data = zlib.decompress(bytes.fromhex(text))
    check(len(data)%width==0,"Bad archive")
    return [int.from_bytes(data[i:i+width],"little") for i in range(0,len(data),width)]


def propose(i,row,programs,period):
    n,d,s = row
    D,N = [int(x,16) for x in d],[int(x,16) for x in s]
    panels = banks(i,n,D)
    variants = {name:[read(n,D,N,A,expr,period) for expr in programs]
                for name,A in panels.items()}
    # The same pair of checks applies without knowing any logical effect.
    deficient = read(n,D,N[:len(N)//2],panels["wire"],programs[-1],period)
    if N:
        check(deficient["status"]!="ready","Missing repeats produced unjustified unique answer")
    d0 = next(x for x in D if x)
    incompatible = read(n,D,N+[d0&-d0],panels["wire"],programs[-1],period)
    check(incompatible["status"]=="repeat_contradicts_detector","Missed inconsistency")
    return dict(n=n,detectors=store(D,n),changes=store(N,n),detector_count=len(D),
                variation_rank=len(N),variants=variants,
                missing_repeats=dict(need=deficient.get("need"),status=deficient["status"]),
                inconsistent=incompatible["status"])
