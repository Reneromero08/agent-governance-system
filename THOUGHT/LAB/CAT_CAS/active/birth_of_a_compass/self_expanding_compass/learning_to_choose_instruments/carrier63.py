"""Attach the acquired law to the same eight weight groups without losing the previous 56 bits.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from collections import Counter
from functools import lru_cache
import json
import subprocess
import sys
import numpy as np
from source63 import HERE,parent,require,hashes,seal,fetch,OLD
import writer62 as prior
from stack62 import (reopen,vector,mask,write,m,interface,LAYERS,pair,encode,readouts)


def inputs():
    return hashes("source63.py","school63.py","carrier63.py")


@lru_cache(None)
def setup():
    byte,mid,key = prior.load()
    require(key==OLD,"parent")
    _,src,table,low,previous,_ = prior.hardware()
    require(mid==previous,"lost code")
    return parent.fetch("reader62")[0]["writer"],src,table,(low,mid,byte)


def install(config,snapshot,law,undo=False):
    _,src,_,(_,mid,byte) = config
    perm,groups = src[3],src[5]
    model = reopen(snapshot)
    values = vector(model)[mask(model)].numpy()[perm]
    before = values.copy()
    for i,g in enumerate(groups):
        q = LAYERS[(mid>>(2*i))&3]
        if byte>>i&1:
            q += 4 if q<0 else -4
        if law>>i&1:
            direction = -64 if q>=0 else 64
            ids = g["sites"]
            values[ids] = np.ldexp(values[ids],np.array(g["sign"])*direction*(-1 if undo else 1))
    require(np.isfinite(values).all(),"overflow")
    write(model,perm,values)
    return model.export(),int((before!=values).sum())


def read(snapshot,src,table,reverse=False,commuting=False):
    ask,finish = interface(snapshot,src[3],src[4])
    mid = old = law = paid = 0
    digits = []
    try:
        for i,(op,(sign,step,book)) in enumerate(zip(src[-1],table,strict=True)):
            start = -68 if sign==1 else -59
            for j in range(0,128,step):
                got = pair(ask,op,start+j,commuting)
                paid += 2
                if reverse:
                    got = got[::-1]
                if got not in book:
                    continue
                delta,flip = book[got]
                power = (start+j+delta)*sign
                if not -68<=power<=59:
                    return None,paid
                e = (power+36)%64-36
                law |= (e!=power)<<i
                q,r = divmod(e+4,8)
                digits.append(8*flip+r)
                if q not in LAYERS:
                    old |= 1<<i
                    q += 4 if q<0 else -4
                mid |= LAYERS.index(q)<<(2*i)
                break
            else:
                return None,paid
        return (encode(digits),mid,old,law),paid
    finally:
        finish()


def check(config,raw):
    prev,src,table,expected = config
    a,b = reopen(prev["snapshot"]),reopen(raw)
    w,other = src[:2]
    initial = readouts(a,other,w["addresses"])
    final = readouts(b,other,w["addresses"])
    require(len(final)==1016 and (initial==final).all().item(),"drift")
    require(m.project(a).export()==m.project(b).export(),"projection")
    words,paid = read(raw,src,table)
    require(words and words[:3]==expected,"inheritance")
    restored,n = install(config,raw,words[3],True)
    require(restored==prev["snapshot"] and m.ident(restored)==prev["state"],"not restored")
    return words,paid,n


def boot(mode):
    r = subprocess.run([sys.executable,"-IB",str(HERE/"school63.py")],input=b"[]",capture_output=True)
    require(r.returncode==0,r.stderr[:300])
    study = json.loads(r.stdout)
    code = study["code"]
    print("law",code,study["program"],study["result"],flush=True)
    seal("school63",dict(study=study,source=inputs()),mode)
    _,school = fetch("school63")
    config = setup()
    prev,src,table,expected = config
    records = []
    counts = Counter()
    state = None
    for value in range(256):
        raw,n = install(config,prev["snapshot"],value)
        out,p,z = check(config,raw)
        require(out[3]==value and z==n,"new layer")
        rev,x = read(raw,src,table,reverse=True)
        off,y = read(raw,src,table,commuting=True)
        records.append([m.ident(raw),n,p,x,y])
        counts.update(words=1,edits=n,reads=p,controls=x+y,protected=1016,reverse=int(rev==out),
                      scale=int(bool(rev) and rev[1:]==out[1:]),commuting=int(off==out))
        if value==code:
            state = dict(snapshot=raw,state=m.ident(raw),changed=n,paid=p)
        if value%64==63:
            print(dict(counts),flush=True)
    require(len({r[0] for r in records})==256 and state and not counts["commuting"],"word alias")
    seal("carrier63",dict(parent=OLD,source=inputs(),records=records,cost=counts),mode)
    _,hardware = fetch("carrier63")
    seal("reader63",dict(parent=OLD,previous=expected,writer=state,
                         hardware=hardware,school=school),mode)


@lru_cache(None)
def load():
    p,key = fetch("reader63")
    study,s = fetch("school63")
    wires,w = fetch("carrier63")
    require(p["parent"]==wires["parent"]==OLD and p["school"]==s and p["hardware"]==w
            and wires["source"]==study["source"]==inputs(),"binding")
    saved = p["writer"]
    words,paid,n = check(setup(),saved["snapshot"])
    require(list(words[:3])==p["previous"] and words[3]==study["study"]["code"] and
            saved["state"]==m.ident(saved["snapshot"]) and
            [saved["state"],n,paid]==wires["records"][words[3]][:3] and
            [n,paid]==[saved["changed"],saved["paid"]],"cold")
    print("inherited",list(map(hex,words)),n,paid,flush=True)
    return words,key


if __name__=="__main__":
    boot(sys.argv[1])
    load()
