"""Test attached even contrasts and an extra Gaussian prime under a broken link.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tag237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

import json
from fractions import Fraction as Q
from flint import ctx,arb

from panel233 import lattice
from panel235 import draws
from panel234 import perm
from read235 import reverse,matching,SHIFT,LOG
from read236 import P,axes,pair
from stream237 import characters
from bound235 import load,pins
from peel227 import save,digest,mode,need

SRC = ("tag237.py","register237.json","stream237.json","stream237.py","bound235.json",
       "panel235.py","panel235.json","read235.py","read236.py","panel234.py","panel233.py",
       "instrument233.json","peel227.py")
# Triangle inequality for two differences of two log readings at 10 ppm.
TAG_LIMIT = (4*LOG+99998)//99999


def make_packet(k,i,r,data,old):
    if k=="replay":
        a,b = old["triple"][i]
        l,h = [perm(old["seed"],"triple"+str(i)+"."+s,3) for s in ("a","b")]
    else:
        a,x,y,_ = data["samples"][k][i]
        l,h,t = [perm(data["seed"],k+str(i)+"."+s,3) for s in ("a","x","y")]
        b = [x[j]+y[t.index(u)] for j,u in enumerate(h)]
    # Movement happens AFTER recording, so a tag travels with its packet.
    # A new common log gain on each tag pair cancels exactly.
    tags = [r[j][0]-r[j][1] for j in h]
    obs = [[v+2*sign*SHIFT for v in tags] for sign in (1,-1)]
    third = []
    for sign,ids in zip((1,-1),(l,h)):
        third.append([[row[j]-row[j+1]+2*sign*SHIFT for j in range(2,len(row),2)]
                      for row in (r[z] for z in ids)])
    return a,b,obs,third


def third_interval(row,design):
    weights = [w for m,w in design["row"]]
    t = round(Q(sum(w*z for w,z in zip(weights,row,strict=True)),2*LOG))
    cap = (design["bounds"]["radius"]+999999)//10**6+1
    return t-cap,t+cap


def mask(a,b):
    return int(matching(a,b,1))+2*int(matching(a,b,-1))


def bind(a,b,tags):
    good = 0
    answer = 0
    for j,w in enumerate(P):
        if all(abs(tags[0][i]-tags[1][w[i]])<=TAG_LIMIT for i in range(3)):
            good |= 1<<j
            answer |= mask(a,[(b[i][0],b[h][1]) for i,h in enumerate(w)])
    return [good,answer]


def diagnose(a,b):
    # If one column lost its links, that column's multiset must still match.
    # Match the remaining two together. No trusted row alignment is assumed.
    result = []
    for j in range(3):
        axes = [k for k in range(3) if k!=j]
        def subset(p,ix):
            return [[r[k] for k in ix] for r in p]
        result.append(mask(subset(a,axes),subset(b,axes)) &
                      mask(subset(a,[j]),subset(b,[j])))
    return result


def view(packet,readers,design):
    a,b,signals,zrows = packet
    clean = [pair(*axes(rows,r,False),P[0]) for rows,r in zip((a,b),readers)]
    za,zb = [[third_interval(v,design) for v in group] for group in zrows]
    A = [(*e,z) for e,z in zip(clean[0],za)]
    B = [(*e,z) for e,z in zip(clean[1],zb)]
    # For the archived fault the cycle is defined in source order. Both cycles
    # are evaluated so the private display does not select the error direction.
    results = []
    for step in (0,1,2):
        bad = [(B[j][0],B[(j+step)%3][1],B[j][2]) for j in range(3)]
        tags = [signals[0],signals[1][step:]+signals[1][:step]]
        xy = [row[:2] for row in bad]
        entry = dict(xy=mask(clean[0],xy),tag=bind(clean[0],xy,tags),
                     same=bind(clean[0],xy,[[0]*3]*2),three=mask(A,bad),
                     z=mask([[x] for x in za],[[y] for y in zb]),
                     suspect=diagnose(A,bad))
        flipped = [tuple(map(reverse,row)) for row in bad]
        def swap(v):
            return [0,2,1,3][v]
        need(mask(A,flipped)==swap(entry["three"]) and
             diagnose(A,flipped)==list(map(swap,entry["suspect"])),"Frame test")
        test = bind(clean[0],[row[:2] for row in flipped],tags)
        need(test==[entry["tag"][0],swap(entry["tag"][1])],"Tag reflection")
        results.append(entry)
    return results


def run(write):
    ctx.prec,ctx.threads = 192,1
    data,old = load("stream237.json"),load("panel235.json")
    design = load("instrument233.json")["bob"][6]
    need(design["prime"]==[4,1] and design["height"]==1000 and len(design["row"])==21,"Filter")
    readers = load("bound235.json")["readers"]
    sites = [(0,arb(0)),(0,2*arb.pi()/arb(2).log())]+[
        (4*s*m,arb(1)) for m,w in design["row"] for s in (-1,1)]
    calls = {}
    for k in ("replay","balanced","faint"):
        bank = list(draws(old["seed"])) if k=="replay" else list(characters(data["seed"],k))
        raw = lattice(bank,sites)
        cases = []
        for i in range(96):
            packet = make_packet(k,i,raw[3*i:3*i+3],data,old)
            cases.append([packet[2:],view(packet,readers,design)])
        calls[k] = cases
        print(k,len(cases),flush=True)
    wire = (json.dumps(dict(inputs=pins(*SRC),calls=calls),sort_keys=True,separators=(",",":"))+"\n").encode()
    save("tag237.json",wire,write)
    print(digest(wire))


if __name__=="__main__":
    run(mode())
