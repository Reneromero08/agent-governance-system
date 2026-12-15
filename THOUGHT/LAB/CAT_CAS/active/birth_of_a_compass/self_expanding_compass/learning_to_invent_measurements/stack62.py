"""One more reversible exponent bit in each previously discovered weight group.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
import numpy as np
from source62 import base,OLD,require
from stack61 import calibration,readouts,reopen,m,write,vector,mask,interface,pair,LAYERS,encode
from writer61 import load as ancestor


def move(snapshot,source,parent,program,back=False):
    model = reopen(snapshot)
    perm,groups = source[3],source[5]
    x = vector(model)[mask(model)].numpy()[perm]
    before = x.copy()
    for i,g in enumerate(groups):
        layer = LAYERS[(parent>>(2*i))&3]
        jump = 32 if layer<0 else -32
        if program>>i&1:
            x[g["sites"]] = np.ldexp(x[g["sites"]],np.array(g["sign"])*jump*(-1 if back else 1))
    require(np.isfinite(x).all(),"dynamic range")
    write(model,perm,x)
    return model.export(),int((before!=x).sum())


def decode(snapshot,source,table,commute=False,reverse=False):
    probe,verify = interface(snapshot,source[3],source[4])
    low = []
    mid = high = reads = 0
    try:
        for i,(op,(sense,stride,book)) in enumerate(zip(source[-1],table,strict=True)):
            start = -36 if sense==1 else -27
            for j in range(0,64,stride):
                val = pair(probe,op,start+j,commute)
                reads += 2
                if reverse:
                    val = val[::-1]
                if val not in book:
                    continue
                offset,flip = book[val]
                e = (start+j+offset)*sense
                if not -36<=e<=27:
                    return None,reads
                q,r = divmod(e+4,8)
                low.append(8*flip+r)
                if q not in LAYERS:
                    high |= 1<<i
                    q += 4 if q<0 else -4
                mid |= LAYERS.index(q)<<(2*i)
                break
            else:
                return None,reads
        return (encode(low),mid,high),reads
    finally:
        verify()


def setup():
    mid,low,*_,key = ancestor()
    require(key==OLD,"wrong parent")
    parent = base.fetch("reader61")[0]["writer"]
    _,source,table = calibration()
    initial,reads = decode(parent["snapshot"],source,table)
    require(initial==(low,mid,0),"occupied")
    return parent,source,table,low,mid,reads


def inspect(config,snapshot):
    parent,source,table,low,mid,_ = config
    before,net = reopen(parent["snapshot"]),reopen(snapshot)
    wr,old = source[:2]
    prev = readouts(before,old,wr["addresses"])
    now = readouts(net,old,wr["addresses"])
    require(len(now)==1016 and (prev==now).all().item(),"old readouts changed")
    require(m.project(net).export()==m.project(before).export(),"projection")
    words,reads = decode(snapshot,source,table)
    require(words and words[:2]==(low,mid),"lost earlier layer")
    back,count = move(snapshot,source,mid,words[2],True)
    require(back==parent["snapshot"] and m.ident(back)==parent["state"],"rollback")
    return words[2],reads,count
