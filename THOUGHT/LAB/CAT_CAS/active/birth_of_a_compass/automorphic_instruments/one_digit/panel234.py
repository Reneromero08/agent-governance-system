"""Shuffle the independent readers, lift the Picard catalogue and inject mirror twins.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh panel234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
"""

import json
from hashlib import sha256
import subprocess
from flint import ctx,arb

from angular229 import TICKS
from panel233 import lattice
from panel231 import wave
from bound234 import N,REPEAT
from peel227 import HERE,digest,lock,save,mode,need,encoded

BASE = 772
SRC = ("UNLABELED_PLAN234.md","bound234.py","bound234.json","panel234.py","blind234.py",
       "instrument233.json","panel233.py","panel233.json","panel231.py","angular229.py",
       "lattice229.py","picard230.py","produce230.py","blind233.py","peel227.py")


def key(seed,tag,j):
    return sha256(bytes.fromhex(seed)+tag.encode("ascii")+j.to_bytes(4,"big")).digest()


def perm(seed,tag,n):
    return sorted(range(n),key=lambda j:key(seed,tag,j))


def hide(seed,tag,rows):
    # Additional independent common gain per row. Immutable row order
    # within a reader is private, and no cross-reference IDs are supplied.
    def move(j):
        h = int.from_bytes(key(seed,tag+".gain",j)[:6],"big")-2**47
        return [v+h for v in rows[j]]
    return [move(j) for j in perm(seed,tag,len(rows))]


def sites(b):
    return [(s*4*r["m"],arb(r["t"])/1000) for name in ("low","high")
            for r in b["designs"][name]["readers"] for s in (-1,1)]


def transfer_sites(filters):
    ms = sorted({s*i for f in filters for i,w in f["row"] for s in (-1,1)})
    return [(4*m,arb(1)) for m in ms],ms


def cases(seed,start,n):
    return [(BASE+4*j,(int.from_bytes(key(seed,"frequency",j)[:2],"big")%4096)+1,0)
            for j in range(start,start+n)]


def packets(seed,b):
    point = sites(b)
    panels = []
    offset = 0
    def add(rows):
        tag = "group."+str(len(panels))
        a = [[r[j] for j in (0,1,4,5)] for r in rows]
        z = [[r[j] for j in (2,3,6,7)] for r in rows]
        panels.append([hide(seed,tag+".a",a),hide(seed,tag+".b",z)])
    for n in N:
        batch = lattice(cases(seed,offset,n*REPEAT),point)
        for i in range(0,len(batch),n):
            add(batch[i:i+n])
        offset += len(batch)
        print("Unlabeled",n,offset,flush=True)
    # One of the two branch lifts of each level. All 64 selections.
    pic = wave(point)
    for code in range(64):
        add([pair[(code>>j)&1] for j,pair in enumerate(pic)])
    add([r for pair in pic for r in pair])
    return panels,offset


def original(seed,old):
    # Reuse the ORIGINAL readings. Under reflection Alice's eight
    # signed indices are reversed, and Bob's two columns per pair exchange.
    ms = sorted(m for t,m in old["bob"] if t==1000)
    pos = [old["bob"].index([1000,m])+8 for m in ms]
    orig = [(x[:8],[x[i] for i in pos]) for x in old["fresh"]]
    both = orig+[(a[::-1],b[::-1]) for a,b in orig]
    return ms,[[hide(seed,"old.a",list(a)),hide(seed,"old.b",list(b))]
               for rows in (orig,both) for a,b in [zip(*rows,strict=True)]]


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {k:digest(lock(k)) for k in SRC}
    dst = "panel234.json"
    if write:
        seed = subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A",
                                        "--",SRC[0]],cwd=HERE,text=True).strip()
    else:
        seed = json.loads(lock(dst))["seed"]
    need(len(seed) in (40,64),"Registration")
    b = json.loads(lock("bound234.json"))
    old = json.loads(lock("panel233.json"))
    ms,control = original(seed,old)
    groups,start = packets(seed,b)
    trans,z = transfer_sites(json.loads(lock("instrument233.json"))["bob"][5:])
    fresh = [[] for _ in range(48)]
    for i in range(0,len(trans),24):
        block = lattice(cases(seed,start,48),trans[i:i+24])
        for dst_row,row in zip(fresh,block,strict=True):
            dst_row.extend(row)
    # These rows are never available to the reference selector.
    ids = [old["bob"].index([1000,m])+8 for m in z]
    replay = [[r[i] for i in ids] for p in old["pairs"] for r in p]
    data = encoded(dict(inputs=src,seed=seed,ticks=TICKS,old_indices=ms,old=control,
                        panels=groups,transfer_indices=z,fresh=hide(seed,"fresh",fresh),
                        picard=hide(seed,"picard",replay)))
    save(dst,data,write)
    print(len(groups),"panels",len(z),"transfer sites",digest(data))


if __name__=="__main__":
    run(mode())
