"""Measure routes, opaque projections and historical dependencies before scoring.

FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from random import Random
import subprocess
import sys
from frame51 import HERE,require,cw,seal,fetch,sources,checksum
from reference51 import binary_reference
from identify51 import identify
from archive51 import historical

WIDTHS = (1,4,7,32,57,113,223,446,639,4096,16384)


def unknowns():
    rng = Random(51509931)
    for d in WIDTHS:
        for _ in range(8):
            yield d,tuple(rng.randrange(1,d+1)*rng.choice((1,-1)) for j in range(128))


def measure(d,send,method):
    calls = []
    def request(x):
        y = send(x)
        calls.append((x,y))
        return y
    if method=="active":
        proposed,n,work = identify(d,request)
        require(n==len(calls),"incorrect query count")
    else:
        proposed = binary_reference(d,request)
        work = {}
    return dict(proposed=proposed,calls=len(calls),binding=checksum(calls),work=work)


def routes():
    out = {}
    for method in ("old","active","binary"):
        audit = cw.Audit()
        rows = []
        for route in cw.GROUP:
            if method=="old":
                rows.append(dict(proposed=cw.GROUP[cw.measure(audit,route)],calls=len(cw.PROBES)))
            else:
                rows.append(measure(4,lambda x:cw.sense(audit,route,x),method))
        pre,post = audit.pre.hexdigest(),audit.post.hexdigest()
        require(pre==post and audit.disturbed==audit.calls,"restoration")
        out[method] = dict(rows=rows,pre=pre,post=post,trials=audit.calls,moves=audit.moves)
    return out


def predict(mode):
    refs = sources()
    routed = routes()
    trials = []
    for d,select in unknowns():
        def hidden(x):
            return tuple(x[abs(j)-1]*(1 if j>0 else -1) for j in select)
        trials.append([d,measure(d,hidden,"active"),measure(d,hidden,"binary")])
    history = historical()
    seal("predict51",dict(inputs=refs,routes=routed,trials=trials,history=history),mode)


def grade(mode):
    from grade51 import evaluate
    data,tag = fetch("predict51")
    require(data["inputs"]==sources(),"source drift")
    seal("results51",dict(source=tag,**evaluate(data)),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for phase in ("predict","grade"):
            subprocess.run([sys.executable,"-B",str(HERE/"run51.py"),phase,"check"],check=True)
    elif len(sys.argv)==3 and sys.argv[2] in ("record","check"):
        {"predict":predict,"grade":grade}[sys.argv[1]](sys.argv[2])
    else:
        raise SystemExit("run51.py check, or predict|grade record|check")
