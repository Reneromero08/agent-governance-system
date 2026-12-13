"""Change the location of 26 reflection constraints while preserving every wave guide.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh move216.py forecast --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band216 import SEALED, check, committed, finish, options, pins, require
from choose188 import blind_map
from grade_shift212 import product
import policy216
import queue216
from select214 import select
import shift212 as shift
from shift212 import P, PROBES

DESIGN = (116,224,109)
SRC = ("move216.py","MOVE216.md","grade_shift212.py","extension.json","jump.json","policy.json",
       *queue216.SRC,*policy216.SRC)


def inputs():
    ext = queue216.load("extension")["rows"]
    sparse = queue216.load("sparse")["rows"]
    for key in ("queue","jump"):
        for v in queue216.load(key)["additions"]:
            i = v["packet"]
            require(ext[i] is None and sparse[i]["abstained"],"Replaced fit")
            ext[i],sparse[i] = v["extension"],v["sparse"]
    return list(zip(queue216.load("eleven")["packets"],ext,sparse,strict=True))


def products(values):
    return {str(p):product(values[:P.index(p)+1]) for p in PROBES}


def forecast(job,table):
    packet,ext,s = job
    i = s["packet"]
    require(s["abstained"]==(ext is None),"Availability")
    if not ext:
        return dict(packet=i,abstained=True)
    v = shift.predict((packet,ext))
    require(v["union"]==61 and v["receipt"]==s["receipt"],"Budget or tape")
    new = v["answers"]["116"]
    w = new["weights"]
    bank = products(w)
    baseline = s["fit"]["weights"]
    require(products(baseline)==s["products"],"Original products")
    n = P.index(163)
    last = product(baseline[:n]+[w[n]])
    # select() encloses the NEW products. forecast() uses only the OLD fit for
    # its wave and its correction radii. The two are deliberately separated.
    sel = select(dict(s,products=bank,fit=new),s["forecasts"]["primary"])
    pol = policy216.forecast((dict(s,products=bank),dict(primary=sel),table))
    return dict(packet=i,abstained=False,fit=new,receipt=v["receipt"],products=bank,last=last,
                policy=pol,selection=sel)


def run(args):
    committed(*SEALED,"jump")
    src = pins(*SRC)
    table = queue216.load("policy")["table"]
    jobs = inputs()
    args.workers = 1
    with patch.object(shift,"ARMS",{"116":DESIGN}),patch.multiple(shift.joint,LAST=224,P=P), \
            patch.object(shift.design,"LAST",224):
        offsets = shift.offsets("116")
        rows = blind_map(lambda t:forecast(t,table),jobs,args)
    require([v["packet"] for v in rows]==list(range(len(jobs))),"Packet order")
    print("Design",DESIGN,shift.turning(116),"invalid",
          [r["packet"] for r in rows if not r["abstained"] and r["fit"]["faults"]])
    finish("move.json",src,args.write,rows=rows,design=DESIGN,offsets=offsets,turning=shift.turning(116),
           scope="New 61-pair fit for products only. Frozen old sparse guide and its error allowances.")


if __name__=="__main__":
    run(options(__doc__,("forecast",)))
