"""Test one explicit wrong answer on every mesh and bound the entire accurate interval at t=20.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh packet224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from fractions import Fraction as Q
from math import isqrt

from digitbase import HERE, check, finish, options, pins, require
from gas_boxes208 import compare, enclose, units
from queue216 import merge
from score198 import align
from shift212 import P

KEYS = ("sparse","selection","queue","strategy","direct","wave_score","weights","eleven","catalogue")
SRC = ("packet224.py","queue216.py","score198.py","gas_boxes208.py","shift212.py",
       "two_heights_transfer.json","tail_transfer.json","audit_tail_transfer.json","t224_window_test.json",
       *(f"t224_{k}.json" for k in KEYS))
I,H,X = 4,139,Q(-107,100)


def peak(a):
    # Exact lower and upper bounds in millionths of one ppm.
    l = max(Q(r["distance2"][0],r["denominator2"][1]) for r in a)
    u = max(Q(r["distance2"][1],r["denominator2"][0]) for r in a)
    def floor(z):
        return isqrt(z.numerator*10**24//z.denominator)
    return [floor(l),floor(u)+1]


def measure(prefix,box,targets):
    v = [units(*box) if p==H else units(a,a) for p,a in zip(P,prefix)]
    b,*u = enclose(P[:len(v)],v)
    return [[compare(b,d,tuple(units(Q(x),Q(x)) for x in t)) for d,t in zip(u,m,strict=True)]
            for m in targets]


def run(args):
    out = "packet224.json"
    require(not args.write or not (HERE/out).exists(),"Existing result")
    src = pins(*SRC)
    d = {k:check(f"t224_{k}.json") for k in KEYS}
    f = align(d["catalogue"]["forms"],d["eleven"]["packets"],11)[I]
    w = d["weights"]["rows"][I]
    score = d["wave_score"]["arms"]["prime37"]["rows"][I]
    require(f["index"]==w["index"]==score["index"]==5 and score["packet_full"],"Quality")
    s,c = d["sparse"]["rows"],d["selection"]["rows"]
    for item in (d["queue"],d["strategy"]["arms"]["midpoint"]):
        s,c = merge(item,s,c)
    ref, = [a for a in d["direct"]["forms"] if a["index"]==5]
    extended, = [a for a in check("t224_window_test.json")["rows"] if a["index"]==5]
    later = [mesh for group in extended["extra"] for mesh in group]
    z = [*ref["ratios"],*later]
    require(len(z)==6 and d["direct"]["points"][4]==[2.5,20],"Sites")
    def event(name):
        r, = [a for a in check(name+"_transfer.json")["rows"] if a["packet"]==I and a["prime"]==H]
        return r
    short,event2 = event("two_heights"),event("tail")
    require(short["full"]["kind"]==event2["joint"]["kind"]==event2["long"]["kind"]=="wrong_only"
            and event2["outcome"]=="overlap","Selected case")
    values = list(map(Q,w["values"]["139"]))
    fitted = list(map(Q,s[I]["fit"]["weights"][:P.index(157)+1]))
    prefixes = {"fit":fitted}
    for label,j in (("first",0),("second",-1)):
        prefixes[label] = [Q(f[label][p-1]) if p<=31 else Q(w["values"][str(p)][j])
                           for p in P if p<=157]
    # A larger interval than the intersection used in the registered
    # scoring. This contains the full .03 neighborhood of each estimate.
    eps = Q(3,100)
    wide = min(values)-eps,max(values)+eps
    guess = fitted[P.index(H)]
    require(wide[1]<X and all(abs(guess-x)<eps for x in values),"Target")
    rows = []
    for key,weights in prefixes.items():
        for cut in (139,157):
            ws = weights[:P.index(cut)+1]
            ok = measure(ws,(X,X),z)
            old = measure(ws,(guess,guess),z)
            bad = measure(ws,wide,z)
            require(all(r["state"]=="inside" for m in ok for r in m),"Inaccurate witness failed")
            require(all(m[4]["state"]=="excluded" for m in bad),"Accuracy obstruction not certified")
            rows.append(dict(prefix=key,cutoff=cut,witness=peak(sum(ok[:2],[])),original=peak(sum(old[:2],[])),
                             all_meshes=peak(sum(ok,[])),t20=[peak([m[4]]) for m in bad]))
    print([(r["prefix"],r["cutoff"],r["witness"],min(a[0] for a in r["t20"])) for r in rows])
    finish(out,src,args.write,packet=I,index=5,prime=H,witness=str(X),guess=str(guess),values=list(map(str,values)),
           wide=list(map(str,wide)),accurate=short["accurate"],short=short["full"]["outer"],
           long=event2["long"]["outer"],shared=event2["joint"]["outer"],rows=rows,
           scope="A selected numerical example. The witness is a diagnostic after disclosure. "
                 "Integer bounds are millionths of a ppm. The first two meshes are registered. "
                 "The four longer panels test sensitivity only. No change to the official scores.")


if __name__=="__main__":
    run(options(__doc__))
