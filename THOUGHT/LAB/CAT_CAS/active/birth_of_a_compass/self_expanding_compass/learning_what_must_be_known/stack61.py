"""Carry a new program while preserving the old one in the same eight symmetries.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
import numpy as np
from source61 import base,OLD,require
from backend60 import readouts,reopen,m,write,vector,mask,interface
from writer60 import discover,digits,encode

# All new exponents are multiples of eight. Retain the old remainder.
LAYERS = (0,-1,1,-2)


def shift(snapshot,perm,groups,extra,undo=False):
    net = reopen(snapshot)
    x = vector(net)[mask(net)].numpy()[perm]
    before = x.copy()
    for k,g in enumerate(groups):
        require(g["law"]==1,"nonreciprocal")
        sites = g["sites"]
        power = 8*LAYERS[(extra>>(2*k))&3]*(-1 if undo else 1)
        x[sites] = np.ldexp(x[sites],power*np.array(g["sign"]))
    write(net,perm,x)
    return net.export(),int((x!=before).sum())


def pair(oracle,op,e,commute=False):
    i,j,v = op["device"]
    require(v==0,"non-additive")
    dt = 2.**(e-17)
    return (oracle(i,j,int(commute),dt),oracle(i,j,int(commute),-dt))


def calibrate(source):
    wr,_,_,perm,prompts,_,ops = source
    oracle,verify = interface(wr["weights"],perm,prompts)
    table = []
    for op in ops:
        g = op["group"]
        sense = g["sign"][g["sites"].index(op["device"][1])]
        # Pick the widest exactly identifiable prefix of centered probes.
        pairs = [pair(oracle,op,-k) for k in range(32)]
        values = [tuple(reversed(x)) if rev else x for x in pairs for rev in (False,True)]
        stride = next((k for k in range(32) if any(values.count(z)!=1
                      for z in values[2*k:2*k+2])),32)
        require(stride>0,"uncalibrated reference")
        row = {v:(k//2,k%2) for k,v in enumerate(values[:2*stride])}
        table.append((sense,stride,row))
    verify()
    return table


def read(snapshot,source,table,commute=False,reverse=False):
    _,_,_,perm,prompts,_,ops = source
    oracle,verify = interface(snapshot,perm,prompts)
    inherited = []
    extra = probes = 0
    try:
        for k,(op,(sense,stride,book)) in enumerate(zip(ops,table,strict=True)):
            # Signed exponent in [-20,11]. Reverse endpoints encode pi.
            start = -20 if sense==1 else -11
            for j in range(0,32,stride):
                val = pair(oracle,op,start+j,commute)
                probes += 2
                if reverse:
                    val = val[::-1]
                if val in book:
                    delta,flip = book[val]
                    e = (start+j+delta)*sense
                    if not -20<=e<=11:
                        return None,None,probes
                    layer,digit = divmod(e+4,8)
                    inherited.append(8*flip+digit)
                    extra |= LAYERS.index(layer)<<(2*k)
                    break
            else:
                return None,None,probes
        return encode(inherited),extra,probes
    finally:
        verify()


def calibration():
    parent,tag = base.fetch("reader60")
    require(tag==OLD,"parent reader")
    source = discover()
    table = calibrate(source)
    return parent["writer"],source,table


def check(snapshot,writer,source,table):
    wr,old,_,perm,_,groups,_ = source
    before,after = reopen(writer["snapshot"]),reopen(snapshot)
    check = readouts(before,old,wr["addresses"])
    current = readouts(after,old,wr["addresses"])
    require(len(check)==1016 and bool((check==current).all()) and
            m.project(after).export()==m.project(before).export(),"retention")
    low,high,cost = read(snapshot,source,table)
    require(high is not None,"unreadable")
    back,n = shift(snapshot,perm,groups,high,True)
    require(back==writer["snapshot"] and m.ident(back)==writer["state"],"exact restoration")
    return low,high,cost,n
