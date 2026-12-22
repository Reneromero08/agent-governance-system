"""Label the purchased readings, then answer just the requested star at row zero.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the group law from rankings and separate prediction across waves from prediction across primes
OFF-FRAME: linked anonymous rows, odd abelian family, generic real character readings, direct prime access
"""
from source import *


def supply(b,k):
    def get(key):
        return load(key)[k]
    return dict(bank=k,labels=b["cal"]+b["target"],cal=[b["data"][P.index(p)] for p in b["cal"]],
                paid=get("initial"),more=[None if x is None else [q["next"],x] for q,x in
                                          zip(get("questions"),get("extra"))])


def response(b,h):
    def coefficient(p):
        sign=prod(1 if pow(p,(q-1)//2,q)==1 else -1 for q in aux+[q for q,m in b["spec"]])
        w=R(residues(263,262)[p])/262
        for j,(q,m) in zip(b["states"][0],b["spec"]):
            w+=R(j*residues(q,m)[p])/m
        return C(0,w*2*R.pi()).exp()*sign*t[p]/R(p**11).sqrt()
    v=coefficient(h)
    return dict(bit=1 if v.imag>0 else -1,
                star={str(p):round14((v*coefficient(p)).real) for p in P if p!=h})


banks=load("sealed")["banks"]
if sys.argv[1]=="label":
    save("labelled",[supply(b,k) for k,b in enumerate(banks) if "spec" in b])
else:
    t=tau()
    save("links",[response(banks[v["bank"]],p) for v,p in zip(load("labelled"),load("pivots"))])
